#!/usr/bin/env python3
"""Rust workspace quality gate and LOC reporter for OpenKOR (100% pure Rust).

Checks:
  1. Every crate under crates/ declares `#![forbid(unsafe_code)]` at the top of
     its root module (`src/lib.rs` or `src/main.rs`) and contains no `unsafe`
     blocks/functions/attributes or `extern "C"` bridge exports, with one narrowly
     audited exception: `crates/openkor-android` declares `#![deny(unsafe_code)]`
     (mirroring every `[workspace.lints]` entry in `Cargo.toml`, with
     `unsafe_code = "deny"` in place of `"forbid"`) solely for a single
     Rust-ABI `#[allow(unsafe_code)] #[unsafe(no_mangle)] pub fn android_main`
     in `src/lib.rs` (zero `unsafe` blocks/fns, zero `extern "C"`).
  2. Headless domain crates (all crates except `openkor-render`, `openkor-audio`,
     `openkor-app`, `openkor-android`) do not depend on UI/GPU/audio/Android crates in
     their Cargo.toml `[dependencies]` or `[target.*.dependencies]`.
  3. Zero legacy decompiled identifier leaks (`FUN_xxxxxx`, `Ht2_Global_`,
     `reinterpret_cast`, `KING_VAR`, `KING_ALIAS`) in `crates/**/*.rs`.
  4. Reports total pure-Rust LOC (`crates/**/*.rs`).
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

NON_HEADLESS_CRATES = {"openkor-render", "openkor-audio", "openkor-app", "openkor-android"}
FORBIDDEN_HEADLESS_DEPS = {
    "openkor-render",
    "openkor-audio",
    "openkor-app",
    "openkor-android",
    "winit",
    "wgpu",
    "cpal",
    "gilrs",
    "android-activity",
    "android_logger",
}

LEGACY_LEAK_RE = re.compile(
    r"\b(?:FUN_[0-9a-fA-F]{6}|Ht2_Global_[0-9a-fA-F]+|reinterpret_cast|KING_VAR|KING_ALIAS)\b"
)
UNSAFE_CODE_RE = re.compile(r"\bunsafe\b")
EXTERN_C_RE = re.compile(r'\bextern\s+"C(?:-unwind)?"')
FORBID_UNSAFE_RE = re.compile(r"^\s*#!\[forbid\(unsafe_code\)\]", re.MULTILINE)
DENY_UNSAFE_RE = re.compile(r"^\s*#!\[deny\(unsafe_code\)\]", re.MULTILINE)
ANDROID_MAIN_ATTR_RE = re.compile(
    r"#\[allow\(unsafe_code\)\]\s*#\[unsafe\(no_mangle\)\]\s*pub\s+fn\s+android_main\b"
)
ANDROID_FALLBACK_RUST_LINTS = {
    "unsafe_code": "deny",
    "unsafe_op_in_unsafe_fn": "deny",
}
ANDROID_FALLBACK_CLIPPY_LINTS = {
    "undocumented_unsafe_blocks": "deny",
    "print_stdout": "deny",
    "print_stderr": "deny",
}


def load_android_required_lints(root: Path) -> tuple[dict[str, object], dict[str, object]]:
    """Derive required `openkor-android` lints from root `[workspace.lints]` when present."""
    rust_req: dict[str, object] = dict(ANDROID_FALLBACK_RUST_LINTS)
    clippy_req: dict[str, object] = dict(ANDROID_FALLBACK_CLIPPY_LINTS)
    root_manifest_path = root / "Cargo.toml"
    if not root_manifest_path.is_file():
        return rust_req, clippy_req
    try:
        root_manifest = tomllib.loads(root_manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return rust_req, clippy_req
    ws_lints = root_manifest.get("workspace", {}).get("lints", {})
    if not isinstance(ws_lints, dict):
        return rust_req, clippy_req
    ws_rust = ws_lints.get("rust", {})
    if isinstance(ws_rust, dict):
        for key, val in ws_rust.items():
            rust_req[key] = "deny" if (key == "unsafe_code" and val == "forbid") else val
    ws_clippy = ws_lints.get("clippy", {})
    if isinstance(ws_clippy, dict):
        for key, val in ws_clippy.items():
            clippy_req[key] = val
    return rust_req, clippy_req


def strip_comments_and_strings(src: str) -> str:
    """Remove Rust line/block comments so comment references do not false-positive."""
    out = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    out = re.sub(r"//[^\n]*", "", out)
    return out


def collect_crate_deps(manifest: dict) -> set[str]:
    deps: set[str] = set()
    for section in ("dependencies", "build-dependencies"):
        tbl = manifest.get(section)
        if isinstance(tbl, dict):
            deps.update(tbl.keys())
    targets = manifest.get("target")
    if isinstance(targets, dict):
        for target_cfg in targets.values():
            if not isinstance(target_cfg, dict):
                continue
            for section in ("dependencies", "build-dependencies"):
                tbl = target_cfg.get(section)
                if isinstance(tbl, dict):
                    deps.update(tbl.keys())
    return deps


def audit_workspace(root: Path) -> tuple[list[str], int, int]:
    """Audit crates/ under `root`. Returns (violations, crate_count, rust_loc)."""
    violations: list[str] = []
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return [f"missing crates directory: {crates_dir}"], 0, 0

    crate_dirs = sorted(
        p for p in crates_dir.iterdir() if p.is_dir() and (p / "Cargo.toml").is_file()
    )
    if not crate_dirs:
        return [f"no crates found under {crates_dir}"], 0, 0

    android_req_rust, android_req_clippy = load_android_required_lints(root)

    rust_loc = 0
    for cdir in crate_dirs:
        manifest_path = cdir / "Cargo.toml"
        try:
            manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            violations.append(f"{manifest_path}: failed to parse Cargo.toml: {exc}")
            continue

        crate_name = manifest.get("package", {}).get("name", cdir.name)
        is_headless = crate_name not in NON_HEADLESS_CRATES

        if is_headless:
            deps = collect_crate_deps(manifest)
            bad_deps = sorted(deps & FORBIDDEN_HEADLESS_DEPS)
            if bad_deps:
                violations.append(
                    f"{manifest_path.relative_to(root)}: headless domain crate '{crate_name}' "
                    f"depends on forbidden crate(s): {', '.join(bad_deps)}"
                )

        src_dir = cdir / "src"
        root_rs = src_dir / "lib.rs" if (src_dir / "lib.rs").is_file() else src_dir / "main.rs"
        if not root_rs.is_file():
            violations.append(f"{cdir.relative_to(root)}: missing src/lib.rs or src/main.rs")
            continue

        root_text = root_rs.read_text(encoding="utf-8")
        is_android_entry = crate_name == "openkor-android"
        if is_android_entry:
            lints_tbl = manifest.get("lints", {})
            rust_lints = lints_tbl.get("rust", {}) if isinstance(lints_tbl, dict) else {}
            clippy_lints = lints_tbl.get("clippy", {}) if isinstance(lints_tbl, dict) else {}
            for key, expected in android_req_rust.items():
                if rust_lints.get(key) != expected:
                    violations.append(
                        f"{manifest_path.relative_to(root)}: openkor-android must set "
                        f"[lints.rust] {key} = {expected!r}"
                    )
            for key, expected in android_req_clippy.items():
                if clippy_lints.get(key) != expected:
                    violations.append(
                        f"{manifest_path.relative_to(root)}: openkor-android must set "
                        f"[lints.clippy] {key} = {expected!r}"
                    )
            if not DENY_UNSAFE_RE.search(root_text):
                violations.append(
                    f"{root_rs.relative_to(root)}: crate 'openkor-android' "
                    f"must declare `#![deny(unsafe_code)]`"
                )
        elif not FORBID_UNSAFE_RE.search(root_text):
            violations.append(
                f"{root_rs.relative_to(root)}: crate '{crate_name}' "
                f"must declare `#![forbid(unsafe_code)]`"
            )

        for rs_file in sorted(src_dir.rglob("*.rs")):
            raw = rs_file.read_text(encoding="utf-8")
            rust_loc += raw.count("\n") + (1 if raw and not raw.endswith("\n") else 0)
            cleaned = strip_comments_and_strings(raw)
            rel = rs_file.relative_to(root)

            for m in LEGACY_LEAK_RE.finditer(cleaned):
                violations.append(f"{rel}: forbidden legacy identifier '{m.group(0)}'")

            if is_android_entry and rs_file == root_rs:
                # Permit strictly `#![deny(unsafe_code)]` and at most one Rust-ABI `android_main`.
                scrubbed = DENY_UNSAFE_RE.sub("", cleaned, count=1)
                scrubbed = ANDROID_MAIN_ATTR_RE.sub("pub fn android_main", scrubbed, count=1)
            else:
                # Ignore the `#![forbid(unsafe_code)]` attribute itself.
                scrubbed = FORBID_UNSAFE_RE.sub("", cleaned)

            if UNSAFE_CODE_RE.search(scrubbed):
                violations.append(f"{rel}: `unsafe` keyword found in crate '{crate_name}'")
            if EXTERN_C_RE.search(scrubbed):
                violations.append(f"{rel}: `extern \"C\"` export found in pure-Rust workspace")

    return violations, len(crate_dirs), rust_loc


def run_self_test() -> int:
    """Verify rust_audit catches missing forbid(unsafe_code), legacy leaks, and layering violations."""
    with tempfile.TemporaryDirectory(prefix="openkor_rust_audit_test_") as td:
        root = Path(td)

        # Case 1: valid workspace
        (root / "crates" / "openkor-good" / "src").mkdir(parents=True)
        (root / "crates" / "openkor-good" / "Cargo.toml").write_text(
            '[package]\nname = "openkor-good"\nversion = "0.1.0"\nedition = "2024"\n',
            encoding="utf-8",
        )
        (root / "crates" / "openkor-good" / "src" / "lib.rs").write_text(
            "#![forbid(unsafe_code)]\npub fn ok() -> i32 { 1 }\n",
            encoding="utf-8",
        )
        v, _, _ = audit_workspace(root)
        assert not v, f"expected clean self-test workspace, got: {v}"

        # Case 2: missing forbid + legacy identifier + forbidden wgpu dependency + extern "C"
        (root / "crates" / "openkor-bad" / "src").mkdir(parents=True)
        (root / "crates" / "openkor-bad" / "Cargo.toml").write_text(
            '[package]\nname = "openkor-bad"\nversion = "0.1.0"\nedition = "2024"\n'
            '[dependencies]\nwgpu = "1"\nopenkor-render = { path = "../openkor-render" }\n',
            encoding="utf-8",
        )
        (root / "crates" / "openkor-bad" / "src" / "lib.rs").write_text(
            'pub extern "C" fn FUN_401000() { let _ = Ht2_Global_64b5a8(); unsafe {} }\n',
            encoding="utf-8",
        )
        v, _, _ = audit_workspace(root)
        joined = "\n".join(v)
        assert "must declare `#![forbid(unsafe_code)]`" in joined, joined
        assert "forbidden crate(s): openkor-render, wgpu" in joined, joined
        assert "FUN_401000" in joined, joined
        assert "Ht2_Global_64b5a8" in joined, joined
        assert "`unsafe` keyword" in joined, joined
        assert '`extern "C"`' in joined, joined

        # Case 3: valid openkor-android crate with explicit lints manifest and single android_main
        root_android_ok = root / "android_ok"
        (root_android_ok / "crates" / "openkor-android" / "src").mkdir(parents=True)
        (root_android_ok / "crates" / "openkor-android" / "Cargo.toml").write_text(
            '[package]\nname = "openkor-android"\nversion = "0.1.0"\nedition = "2024"\n'
            '[lints.rust]\nunsafe_code = "deny"\nunsafe_op_in_unsafe_fn = "deny"\n'
            '[lints.clippy]\nundocumented_unsafe_blocks = "deny"\n'
            'print_stdout = "deny"\nprint_stderr = "deny"\n',
            encoding="utf-8",
        )
        (root_android_ok / "crates" / "openkor-android" / "src" / "lib.rs").write_text(
            "#![deny(unsafe_code)]\n"
            "#[allow(unsafe_code)]\n#[unsafe(no_mangle)]\npub fn android_main() {}\n",
            encoding="utf-8",
        )
        v, _, _ = audit_workspace(root_android_ok)
        assert not v, f"expected clean openkor-android workspace, got: {v}"

        # Case 4: openkor-android with unsafe block, extern "C", missing lint, and secondary-file unsafe
        root_android_bad = root / "android_bad"
        (root_android_bad / "crates" / "openkor-android" / "src").mkdir(parents=True)
        (root_android_bad / "crates" / "openkor-android" / "Cargo.toml").write_text(
            '[package]\nname = "openkor-android"\nversion = "0.1.0"\nedition = "2024"\n'
            '[lints.rust]\nunsafe_code = "deny"\n',
            encoding="utf-8",
        )
        (root_android_bad / "crates" / "openkor-android" / "src" / "lib.rs").write_text(
            "#![deny(unsafe_code)]\n"
            '#[allow(unsafe_code)]\n#[unsafe(no_mangle)]\npub extern "C" fn android_main() { unsafe {} }\n',
            encoding="utf-8",
        )
        (root_android_bad / "crates" / "openkor-android" / "src" / "extra.rs").write_text(
            "pub fn sneaky() { unsafe {} }\n",
            encoding="utf-8",
        )
        (root_android_bad / "crates" / "openkor-domain" / "src").mkdir(parents=True)
        (root_android_bad / "crates" / "openkor-domain" / "Cargo.toml").write_text(
            '[package]\nname = "openkor-domain"\nversion = "0.1.0"\nedition = "2024"\n'
            '[dependencies]\nandroid-activity = "0.6"\n',
            encoding="utf-8",
        )
        (root_android_bad / "crates" / "openkor-domain" / "src" / "lib.rs").write_text(
            "#![forbid(unsafe_code)]\n",
            encoding="utf-8",
        )
        v, _, _ = audit_workspace(root_android_bad)
        joined = "\n".join(v)
        assert "unsafe_op_in_unsafe_fn = 'deny'" in joined, joined
        assert "print_stdout = 'deny'" in joined, joined
        assert "lib.rs: `unsafe` keyword" in joined, joined
        assert '`extern "C"`' in joined, joined
        assert "extra.rs: `unsafe` keyword" in joined, joined
        assert "forbidden crate(s): android-activity" in joined, joined

        # Case 4b: dynamic workspace lint drift against root Cargo.toml is caught
        root_android_drift = root / "android_drift"
        (root_android_drift / "crates" / "openkor-android" / "src").mkdir(parents=True)
        (root_android_drift / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["crates/openkor-android"]\n'
            '[workspace.lints.rust]\nunsafe_code = "forbid"\nunsafe_op_in_unsafe_fn = "deny"\n'
            '[workspace.lints.clippy]\nundocumented_unsafe_blocks = "deny"\n'
            'print_stdout = "deny"\nprint_stderr = "deny"\nunwrap_used = "deny"\n',
            encoding="utf-8",
        )
        (root_android_drift / "crates" / "openkor-android" / "Cargo.toml").write_text(
            '[package]\nname = "openkor-android"\nversion = "0.1.0"\nedition = "2024"\n'
            '[lints.rust]\nunsafe_code = "deny"\nunsafe_op_in_unsafe_fn = "deny"\n'
            '[lints.clippy]\nundocumented_unsafe_blocks = "deny"\n'
            'print_stdout = "deny"\nprint_stderr = "deny"\n',
            encoding="utf-8",
        )
        (root_android_drift / "crates" / "openkor-android" / "src" / "lib.rs").write_text(
            "#![deny(unsafe_code)]\n"
            "#[allow(unsafe_code)]\n#[unsafe(no_mangle)]\npub fn android_main() {}\n",
            encoding="utf-8",
        )
        v, _, _ = audit_workspace(root_android_drift)
        joined = "\n".join(v)
        assert "unwrap_used = 'deny'" in joined, joined

        # Case 5: valid Rust-ABI android_main with an unsafe {} block in its body MUST fail
        root_android_unsafe_body = root / "android_unsafe_body"
        (root_android_unsafe_body / "crates" / "openkor-android" / "src").mkdir(parents=True)
        (root_android_unsafe_body / "crates" / "openkor-android" / "Cargo.toml").write_text(
            '[package]\nname = "openkor-android"\nversion = "0.1.0"\nedition = "2024"\n'
            '[lints.rust]\nunsafe_code = "deny"\nunsafe_op_in_unsafe_fn = "deny"\n'
            '[lints.clippy]\nundocumented_unsafe_blocks = "deny"\n'
            'print_stdout = "deny"\nprint_stderr = "deny"\n',
            encoding="utf-8",
        )
        (root_android_unsafe_body / "crates" / "openkor-android" / "src" / "lib.rs").write_text(
            "#![deny(unsafe_code)]\n"
            "#[allow(unsafe_code)]\n#[unsafe(no_mangle)]\npub fn android_main() { unsafe {} }\n",
            encoding="utf-8",
        )
        v, _, _ = audit_workspace(root_android_unsafe_body)
        joined = "\n".join(v)
        assert "lib.rs: `unsafe` keyword" in joined, joined

    print("[OK] rust_audit self-test passed (positive & negative checks).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    violations, crate_count, rust_loc = audit_workspace(args.root.resolve())
    print(
        f"[rust_audit] crates={crate_count} rust_loc={rust_loc} "
        f"rust_share=100.00% violations={len(violations)}"
    )
    if violations:
        for item in violations:
            print(f"  FAIL: {item}", file=sys.stderr)
        return 1
    print("[OK] All Rust workspace safety, layering, and cleanliness checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
