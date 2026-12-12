# CLAUDE.md

Guidance for Claude Code in this repository.

## Coding checks

Two checks for every change in this repo. They were chosen by rerunning past fixes with and without each candidate rule. If either conflicts with a project rule elsewhere in this file, the project rule wins.

### Verify before you claim done

Evidence comes before claims. Do not say something passes, works or is fixed unless you ran the check that proves it, in this session, and read its output.

Before any status claim:

1. Name the command that proves the claim.
2. Run it in full, fresh.
3. Read the whole output, check the exit code and count the failures.
4. If the output does not confirm the claim, give the real status with the evidence. If it does, give the claim with the evidence.

| Claim | Needs | Not enough |
|---|---|---|
| Tests pass | Test output with 0 failures | An earlier run, "should pass" |
| Lint is clean | Linter output with 0 errors | A partial check |
| Build works | Build command exits 0 | Lint passing |
| Bug is fixed | The original symptom tested and now passing | Code changed, assumed fixed |
| Regression test works | Seen failing before the fix and passing after | Passing once |
| Request is done | Each part of the request checked off | Tests passing |

If you are about to write "should", "probably" or "seems to", or about to commit without running the checks, stop and run them.

Adapted from the "verification-before-completion" skill in [superpowers](https://github.com/obra/superpowers/blob/522986dabe61efd8bee711a6ffe30df679cf6195/skills/verification-before-completion/SKILL.md) by Jesse Vincent, pinned at commit 522986d. MIT License, Copyright (c) 2025 Jesse Vincent.

### Insecure defaults

When code reads configuration, environment variables or settings, ask what happens when the value is missing. The unconfigured state has to be the safe one.

- **Security switches:** a missing flag must never turn off auth, permission checks, signature checks, rate limits or input validation. Judge a switch by its value when unset, not by its name.
- **Access:** no wildcard CORS, public buckets, world-writable files, open RLS policies or broad grants, whether hard-coded or as a fallback. New tables, functions and roles start locked down.
- **Secrets:** never fall back to a built-in key, token, password or signing secret when the env var is missing. Fail at startup instead.
- **Credentials:** no seeded admin accounts, demo passwords or sample keys that a real deployment would accept.
- **Debug detail:** stack traces, driver errors and debug endpoints stay out of responses and readable logs unless deliberately turned on.
- **Crypto:** no MD5, SHA-1 or non-random generators for passwords, tokens or signatures, and no turning off TLS or signature verification.

Before reporting a finding, trace the value to where it is enforced. Skip flags that are read but never used, and defaults that are already safe.

Our own summary of the categories in the [insecure-defaults](https://github.com/trailofbits/skills/tree/c8b882174a4a67ef0ff56ea9eb1f02fd62e764e5/plugins/insecure-defaults) plugin by Trail of Bits, pinned at commit c8b8821. Its text is licensed CC BY-SA 4.0 and none of it is copied here.
