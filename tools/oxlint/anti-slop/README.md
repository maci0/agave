# anti-slop (vendored)

Custom oxlint rules loaded by `.oxlintrc.json` via `jsPlugins[].specifier: ./tools/oxlint/anti-slop/index.ts`.

- Upstream: https://github.com/dmmulroy/anti-slop
- Vendored because oxlint resolves JS plugins by path; `VENDORED.sha256` pins reviewed sources against drift (avoiding npm install).

## Local patches

Two minimal, behaviour-preserving edits so the vendored sources typecheck
under this repo's `tsconfig.json` (which includes this directory):

- `rules/no-runtime-typeof.ts`: `option.allowInTypeGuards` becomes
  `option["allowInTypeGuards"]` (TS4111: index-signature access).
- `shared/dictionary-types.ts`: the `unsafeMembers[0]` ternary binds
  `first` and checks `first !== undefined` (TS2322 under
  `noUncheckedIndexedAccess`).

Everything else is unmodified upstream.

## Pinning

`VENDORED.sha256` hashes every vendored `.ts` file and is enforced by `zig build check-pins`. Because the upstream commit is unrecorded, this manifest anchors provenance until re-vendoring from a named commit (which must also add upstream's LICENSE). See `NOTICE.md`.

`tools/oxlint/anti-slop/**` is in `.oxlintrc.json` `ignorePatterns` as third-party code.
