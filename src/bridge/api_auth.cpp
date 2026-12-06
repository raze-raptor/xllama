// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/api_auth.h"

#include <cctype>

namespace xllama {

namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.remove_suffix(1);
    return s;
}

// Length-independent of where the first difference is.
bool equal_ct(std::string_view a, std::string_view b) {
    unsigned char diff = a.size() == b.size() ? 0 : 1;
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i)
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

} // namespace

ApiTokenPolicy api_token_policy(bool file_present, std::string_view text) {
    ApiTokenPolicy p;
    if (!file_present)
        return p;
    p.required = true;
    while (!text.empty()) {
        const size_t eol = text.find('\n');
        const std::string_view line = trim(text.substr(0, eol));
        text = eol == std::string_view::npos ? std::string_view{} : text.substr(eol + 1);
        if (line.empty() || line.front() == '#')
            continue;
        for (char c : line)
            if (std::isspace(static_cast<unsigned char>(c)) ||
                !std::isprint(static_cast<unsigned char>(c))) {
                p.invalid = true;
                return p;
            }
        p.token = std::string(line);
        break;
    }
    p.invalid = p.token.size() < kApiTokenMinLength;
    if (p.invalid)
        p.token.clear();
    return p;
}

bool api_token_allowed(const ApiTokenPolicy& policy, bool exempt, bool has_authorization,
                       std::string_view authorization) {
    if (!policy.required || exempt)
        return true;
    if (policy.invalid || !has_authorization)
        return false;
    constexpr std::string_view scheme = "bearer ";
    if (authorization.size() <= scheme.size())
        return false;
    for (size_t i = 0; i < scheme.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(authorization[i])) != scheme[i])
            return false;
    return equal_ct(trim(authorization.substr(scheme.size())), policy.token);
}

std::string describe_api_token_policy(const ApiTokenPolicy& policy) {
    if (!policy.required)
        return "off (no api-token.txt; trusted LAN only)";
    if (policy.invalid)
        return "INVALID api-token.txt (need one token of at least " +
               std::to_string(kApiTokenMinLength) + " printable characters); refusing all routes";
    return "required (" + std::to_string(policy.token.size()) + " characters)";
}

} // namespace xllama
