// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// LAN API bearer token (api-token.txt).

#include <doctest/doctest.h>

#include "xllama/api_auth.h"
#include "xllama/http_framing.h"

using namespace xllama;

static const char* kTok = "0123456789abcdef0123";

TEST_CASE("api_auth: no file keeps the old behaviour") {
    const ApiTokenPolicy p = api_token_policy(false, "");
    CHECK_FALSE(p.required);
    CHECK(api_token_allowed(p, false, false, ""));
}

TEST_CASE("api_auth: a token is required on every non-exempt route") {
    const ApiTokenPolicy p = api_token_policy(true, std::string("# comment\n\n  ") + kTok + "  \n");
    REQUIRE(p.required);
    REQUIRE_FALSE(p.invalid);
    CHECK(api_token_allowed(p, false, true, std::string("Bearer ") + kTok));
    CHECK(api_token_allowed(p, false, true, std::string("bearer ") + kTok));
    CHECK(api_token_allowed(p, true, false, "")); // health and preflight
    CHECK_FALSE(api_token_allowed(p, false, false, ""));
    CHECK_FALSE(api_token_allowed(p, false, true, kTok));
    CHECK_FALSE(api_token_allowed(p, false, true, "Bearer 0123456789abcdef012"));
    CHECK_FALSE(api_token_allowed(p, false, true, "Bearer 0123456789abcdef01234"));
    CHECK_FALSE(api_token_allowed(p, false, true, "Basic Zm9vOmJhcg=="));
    CHECK_FALSE(api_token_allowed(p, false, true, "Bearer "));
}

TEST_CASE("api_auth: a broken file fails closed") {
    for (const char* text : {"", "# only a comment\n", "short", "has space inside123456"}) {
        const ApiTokenPolicy p = api_token_policy(true, text);
        CHECK(p.required);
        CHECK(p.invalid);
        CHECK_FALSE(api_token_allowed(p, false, true, std::string("Bearer ") + text));
        CHECK(describe_api_token_policy(p).find("INVALID") != std::string::npos);
    }
}

TEST_CASE("api_auth: the log line never carries the token") {
    const ApiTokenPolicy p = api_token_policy(true, kTok);
    CHECK(describe_api_token_policy(p).find(kTok) == std::string::npos);
}

TEST_CASE("api_auth: the head parser keeps Authorization and refuses conflicts") {
    const HttpHead h =
        parse_http_head("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer x\r\n\r\n");
    CHECK(h.status == 0);
    CHECK(h.has_authorization);
    CHECK(h.authorization == "Bearer x");
    const HttpHead c = parse_http_head(
        "GET / HTTP/1.1\r\nAuthorization: Bearer x\r\nAuthorization: Bearer y\r\n\r\n");
    CHECK(c.status == 400);
}
