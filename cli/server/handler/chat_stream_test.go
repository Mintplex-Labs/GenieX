// Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

package handler

import "testing"

func TestMatchToolCallStart(t *testing.T) {
	cases := []struct {
		name      string
		in        string
		confirmed bool
		possible  bool
	}{
		{"hermes tag", "<tool_call>\n{\"name\": \"f\"}", true, true},
		{"gemma4 marker", "<|tool_call>call:get_weather{}", true, true},
		{"json tool call", `{"name": "get_weather", "arguments": {}}`, true, true},
		{"json with whitespace", "{ \n\t\"name\": \"x\"", true, true},
		{"partial hermes tag", "<tool_c", false, true},
		{"partial gemma4 marker", "<|tool_call>ca", false, true},
		{"partial json key", `{"na`, false, true},
		{"bare brace awaiting bytes", "{", false, true},
		{"think tag", "<think>", false, false},
		{"html tag", "<div>", false, false},
		{"plain object", "{x: 1}", false, false},
		{"json non-tool object", `{"foo": 1}`, false, false},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			confirmed, possible := matchToolCallStart(tt.in)
			if confirmed != tt.confirmed || possible != tt.possible {
				t.Errorf("matchToolCallStart(%q) = (%v, %v), want (%v, %v)",
					tt.in, confirmed, possible, tt.confirmed, tt.possible)
			}
		})
	}
}
