// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Bearer token for the LAN API (#968's next step). When
// LocalState\api-token.txt holds a token, every route except the health probe
// and the CORS preflight needs "Authorization: Bearer <token>". Without the
// file the endpoint behaves as before (trusted LAN only). The OpenAI and
// Ollama SDKs send this header from their api_key setting. Plain HTTP still:
// the token stops other LAN hosts and pages, not someone who can sniff the LAN.
// WinRT-free; the UWP server applies it.
#pragma once

#include <string>
#include <string_view>

namespace xllama {

inline constexpr std::string_view kApiTokenFile = "api-token.txt";
// A shorter token is refused at listener start: the file is treated as broken.
inline constexpr size_t kApiTokenMinLength = 16;

struct ApiTokenPolicy {
    bool required = false; // false: no file, every request is served as before
    bool invalid = false;  // file present but no usable token: refuse everything
    std::string token;
};

// The file's text: the first non-blank, non-'#' line, trimmed. A token shorter
// than kApiTokenMinLength or with whitespace inside makes the policy invalid,
// which fails closed (a typo must not open the endpoint).
ApiTokenPolicy api_token_policy(bool file_present, std::string_view text);

// True when the request may proceed. `exempt` is the health probe and preflight.
bool api_token_allowed(const ApiTokenPolicy& policy, bool exempt, bool has_authorization,
                       std::string_view authorization);

// One log line for xllama.log; never contains the token.
std::string describe_api_token_policy(const ApiTokenPolicy& policy);

} // namespace xllama
