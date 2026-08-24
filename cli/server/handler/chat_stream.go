// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package handler

import (
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand/v2"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/openai/openai-go/v3"

	geniex_sdk "github.com/qualcomm/GenieX/bindings/go"
	"github.com/qualcomm/GenieX/cli/server/utils"
)

// Local types so finish_reason serializes as null on intermediate chunks and a
// value on the terminal chunk; openai-go's plain-string field can't (#1243).
type streamDelta struct {
	Role             string                                          `json:"role,omitempty"`
	Content          string                                          `json:"content,omitempty"`
	ReasoningContent string                                          `json:"reasoning_content,omitempty"`
	ToolCalls        []openai.ChatCompletionChunkChoiceDeltaToolCall `json:"tool_calls,omitempty"`
}

type streamChoice struct {
	Index        int64       `json:"index"`
	Delta        streamDelta `json:"delta"`
	FinishReason *string     `json:"finish_reason"` // null until the final chunk
}

type streamChunk struct {
	Object  string                  `json:"object"`
	Choices []streamChoice          `json:"choices"`
	Usage   *openai.CompletionUsage `json:"usage,omitempty"`
}

const streamChunkObject = "chat.completion.chunk"

func contentChunk(content string) streamChunk {
	return streamChunk{
		Object: streamChunkObject,
		Choices: []streamChoice{{
			Delta: streamDelta{Role: string(openai.MessageRoleAssistant), Content: content},
		}},
	}
}

func tokenChunk(text string, reasoning bool) streamChunk {
	delta := streamDelta{Role: string(openai.MessageRoleAssistant)}
	if reasoning {
		delta.ReasoningContent = text
	} else {
		delta.Content = text
	}
	return streamChunk{Object: streamChunkObject, Choices: []streamChoice{{Delta: delta}}}
}

func finishChunk(reason string) streamChunk {
	return streamChunk{
		Object:  streamChunkObject,
		Choices: []streamChoice{{FinishReason: &reason}},
	}
}

func usageChunk(u openai.CompletionUsage) streamChunk {
	return streamChunk{Object: streamChunkObject, Choices: []streamChoice{}, Usage: &u}
}

func toolCallChunk(call openai.ChatCompletionMessageFunctionToolCallFunction) streamChunk {
	return streamChunk{
		Object: streamChunkObject,
		Choices: []streamChoice{{
			Delta: streamDelta{
				ToolCalls: []openai.ChatCompletionChunkChoiceDeltaToolCall{{
					ID:   fmt.Sprintf("call_%d", rand.Uint32()),
					Type: "function",
					Function: openai.ChatCompletionChunkChoiceDeltaToolCallFunction{
						Name:      call.Name,
						Arguments: call.Arguments,
					},
				}},
			},
		}},
	}
}

// profile is read only after wait() returns, when generation has filled it.
func streamPlainText(c *gin.Context, dataCh <-chan string, wait func() error, includeUsage bool, profile *geniex_sdk.ProfileData, render tokenRender) {
	c.Stream(func(w io.Writer) bool {
		r, ok := <-dataCh
		if ok {
			if chunk, emit := render(r); emit {
				c.SSEvent("", chunk)
			}
			return true
		}
		// A context window exhausted mid-stream is a normal truncated completion
		// (finish_reason=length): fall through to the finish chunk. Other errors
		// (including a too-long prompt) are surfaced as an error event.
		if err := wait(); err != nil && !errors.Is(err, geniex_sdk.ErrLlmTokenizationContextLength) {
			c.SSEvent("", map[string]any{"error": err.Error(), "code": geniex_sdk.SDKErrorCode(err)})
			return false
		}
		c.SSEvent("", finishChunk(mapFinishReason(profile.StopReason)))
		if includeUsage {
			c.SSEvent("", usageChunk(profile2Usage(*profile)))
		}
		c.SSEvent("", "[DONE]")
		return false
	})
}

// Tool-call start markers watched for while streaming. JSON tool calls have
// no wrapper tag, so a leading `{"name"` (whitespace allowed after the brace)
// stands in for them.
var toolCallMarkers = []string{"<tool_call>", "<|tool_call>call:"}

// jsonToolCallStart reports whether s, which begins with '{', is (or could
// still become, given more bytes) the start of a `{"name"...}` tool call.
func jsonToolCallStart(s string) (confirmed, possible bool) {
	const key = `"name"`
	i := 1
	for i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n') {
		i++
	}
	rest := s[i:]
	if len(rest) >= len(key) {
		ok := strings.HasPrefix(rest, key)
		return ok, ok
	}
	return false, strings.HasPrefix(key, rest)
}

// matchToolCallStart classifies s, whose first byte is '<' or '{', as a
// confirmed tool-call start, a possible one awaiting more bytes, or neither.
func matchToolCallStart(s string) (confirmed, possible bool) {
	for _, m := range toolCallMarkers {
		if strings.HasPrefix(s, m) {
			return true, true
		}
		if len(s) < len(m) && strings.HasPrefix(m, s) {
			possible = true
		}
	}
	if s[0] == '{' {
		c, p := jsonToolCallStart(s)
		confirmed = confirmed || c
		possible = possible || p
	}
	return confirmed, possible
}

// Streams text deltas live until a tool-call start is detected, then buffers
// the remainder and emits it as a single tool-call chunk. Buffering the whole
// generation (the previous behaviour) froze the stream for plain-text replies
// whenever tools were attached; now only the tool call itself is withheld.
// The full generation is still parsed once the stream ends, so a parse
// failure degrades to the old emit-everything-as-content flow.
func streamToolCall(c *gin.Context, dataCh <-chan string, wait func() error, includeUsage bool, profile *geniex_sdk.ProfileData) {
	buffer := strings.Builder{} // full generation, parsed at end of stream
	flushed := 0                // bytes of buffer already emitted as content
	toolMode := false           // confirmed tool-call start seen; stop emitting

	// flushSafe emits every unflushed byte that can no longer belong to a
	// tool-call start, holding back candidate marker prefixes until they
	// either confirm (toolMode) or diverge (ordinary content).
	flushSafe := func() {
		s := buffer.String()
		for !toolMode && flushed < len(s) {
			i := flushed
			for i < len(s) && s[i] != '<' && s[i] != '{' {
				i++
			}
			if i > flushed {
				c.SSEvent("", contentChunk(s[flushed:i]))
				flushed = i
			}
			if i == len(s) {
				return
			}
			confirmed, possible := matchToolCallStart(s[i:])
			if confirmed {
				toolMode = true
				return
			}
			if possible {
				return // candidate prefix; wait for more bytes
			}
			c.SSEvent("", contentChunk(s[i:i+1]))
			flushed = i + 1
		}
	}

	c.Stream(func(w io.Writer) bool {
		r, ok := <-dataCh
		if ok {
			buffer.WriteString(r)
			flushSafe()
			return true
		}
		// A context window exhausted mid-stream is a normal truncated completion:
		// fall through and emit what was buffered. Other errors (including a
		// too-long prompt) are surfaced as an error event.
		if err := wait(); err != nil && !errors.Is(err, geniex_sdk.ErrLlmTokenizationContextLength) {
			slog.Error("Generation error", "error", err)
			c.SSEvent("", map[string]any{"error": err.Error(), "code": geniex_sdk.SDKErrorCode(err)})
			return false
		}
		finishReason := "tool_calls"
		full := buffer.String()
		toolCall, err := utils.ParseToolCalls(full)
		if err != nil {
			slog.Warn("Tool call parse error, fallback to text", "error", err)
			finishReason = mapFinishReason(profile.StopReason)
			if flushed < len(full) {
				c.SSEvent("", contentChunk(full[flushed:]))
			}
		} else {
			c.SSEvent("", toolCallChunk(toolCall))
		}
		c.SSEvent("", finishChunk(finishReason))
		if includeUsage {
			c.SSEvent("", usageChunk(profile2Usage(*profile)))
		}
		c.SSEvent("", "[DONE]")
		return false
	})
}
