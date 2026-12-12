# CLAUDE.md

Guidance for Claude Code in this repository.

## Coding discipline (Karpathy-inspired)

Four habits for every change in this repo. If one of them conflicts with a project rule elsewhere in this file, the project rule wins. For a one-line fix, use judgment.

1. **Think first.** State what you are assuming. If the request can be read more than one way, lay out the readings instead of quietly picking one. If something is unclear, stop and ask. If a simpler approach exists, say so.
2. **Keep it simple.** Write the least code that solves the problem. No features, options or abstractions nobody asked for, and no handling for cases that cannot happen. If it could be a quarter of the length, rewrite it.
3. **Change only what you must.** Do not reformat, refactor or "improve" nearby code, and match the existing style. Mention unrelated dead code instead of deleting it, but do remove imports, variables and functions that your own change left unused. Every changed line should trace back to the request.
4. **Define done, then check it.** Turn the task into something you can verify, such as a test that fails first and then passes, or a check that runs before and after. For multi-step work, write a short plan with a check for each step, and keep going until the checks pass.

These habits are working when diffs get smaller, fewer changes are rewritten for being overbuilt, and questions come before the code rather than after the mistake.

Adapted from [andrej-karpathy-skills](https://github.com/forrestchang/andrej-karpathy-skills) by forrestchang (MIT License), a community write-up of Andrej Karpathy's observations on common LLM coding mistakes. It is not written by Karpathy.
