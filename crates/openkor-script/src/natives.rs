//! All 107 retail R4RS/R5RS built-in Scheme natives (`k_schNatives`, `src/script/natives.cpp`).
//!
//! Preserves exact retail binding names (including `"quotent"`, `"reminder"`,
//! `"make-rectangilar"`, `"vector-set!"`), retail error/silent-`Nil` asymmetry,
//! 28 retail numeric stubs (4 two-arg + 24 one-arg), CP1251↔UTF-8 port boundaries,
//! and step-budget DoS charging, while fixing pre-existing C++ `SchEmbd_Copy`,
//! `Nat_NumberToString`, and 64-bit byte-offset bugs.

use std::ops::{Add, Div, Mul, Sub};

use openkor_formats::cp1251::encode_cp1251;

use crate::host::{ScriptHost, VmDiagnostic};
use crate::number::{NumberCmpOp, ScriptNumber};
use crate::reader::parse_number_bytes_with;
use crate::vm::{
    EnvId, MAX_CONTAINER_LEN, PORT_MODE_INPUT, PORT_MODE_OUTPUT, PortId, PortKind, ScriptVm, Value,
    cp1251_byte_to_char,
};

/// Enumeration of all 107 retail built-in Scheme procedures from `k_schNatives`
/// (`src/script/evaluator.cpp:2244-2352`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NativeId {
    InternalMacroExpand,
    EqvP,
    EqP,
    EqualP,
    NumberP,
    ComplexP,
    RealP,
    RationalP,
    IntegerP,
    ExactP,
    InexactP,
    NumEq,
    NumLt,
    NumGt,
    NumLe,
    NumGe,
    Plus,
    Minus,
    Times,
    Divide,
    Quotent,
    Reminder,
    Modulo,
    Numerator,
    Denominator,
    Floor,
    Ceiling,
    Truncate,
    Round,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Sqrt,
    Expt,
    MakeRectangilar,
    MakePolar,
    RealPart,
    ImagPart,
    Magnitude,
    Angle,
    ExactToInexact,
    InexactToExact,
    NumberToString,
    StringToNumber,
    PairP,
    Cons,
    Car,
    Cdr,
    SetCar,
    SetCdr,
    SymbolP,
    SymbolToString,
    StringToSymbol,
    CharP,
    CharEq,
    CharLt,
    CharGt,
    CharLe,
    CharGe,
    CharToInteger,
    IntegerToChar,
    MakeString,
    StringP,
    StringLength,
    StringRef,
    StringSet,
    VectorP,
    MakeVector,
    ListToVector,
    VectorLength,
    VectorRef,
    VectorSet,
    ProcedureP,
    SchemeReportEnvironment,
    NullEnvironment,
    InteractionEnvironment,
    InputPortP,
    OutputPortP,
    CurrentInputPort,
    CurrentOutputPort,
    OpenInputFile,
    OpenOutputFile,
    CloseInputPort,
    CloseOutputPort,
    ReadChar,
    PeekChar,
    EofObjectP,
    CharReadyP,
    WriteChar,
    Read,
    Write,
    Exception,
    StringAppend,
    Reverse,
    Not,
    NullP,
    List,
    Caar,
    Cadr,
    Cdar,
    Cddr,
}

/// Complete 107-entry retail built-in native table in `k_schNatives` order.
pub const BUILTIN_NATIVES: [(NativeId, &str); 107] = [
    (NativeId::InternalMacroExpand, "internal-macro-expand"),
    (NativeId::EqvP, "eqv?"),
    (NativeId::EqP, "eq?"),
    (NativeId::EqualP, "equal?"),
    (NativeId::NumberP, "number?"),
    (NativeId::ComplexP, "complex?"),
    (NativeId::RealP, "real?"),
    (NativeId::RationalP, "rational?"),
    (NativeId::IntegerP, "integer?"),
    (NativeId::ExactP, "exact?"),
    (NativeId::InexactP, "inexact?"),
    (NativeId::NumEq, "="),
    (NativeId::NumLt, "<"),
    (NativeId::NumGt, ">"),
    (NativeId::NumLe, "<="),
    (NativeId::NumGe, ">="),
    (NativeId::Plus, "+"),
    (NativeId::Minus, "-"),
    (NativeId::Times, "*"),
    (NativeId::Divide, "/"),
    (NativeId::Quotent, "quotent"),
    (NativeId::Reminder, "reminder"),
    (NativeId::Modulo, "modulo"),
    (NativeId::Numerator, "numerator"),
    (NativeId::Denominator, "denominator"),
    (NativeId::Floor, "floor"),
    (NativeId::Ceiling, "ceiling"),
    (NativeId::Truncate, "truncate"),
    (NativeId::Round, "round"),
    (NativeId::Exp, "exp"),
    (NativeId::Log, "log"),
    (NativeId::Sin, "sin"),
    (NativeId::Cos, "cos"),
    (NativeId::Tan, "tan"),
    (NativeId::Asin, "asin"),
    (NativeId::Acos, "acos"),
    (NativeId::Atan, "atan"),
    (NativeId::Atan2, "atan2"),
    (NativeId::Sqrt, "sqrt"),
    (NativeId::Expt, "expt"),
    (NativeId::MakeRectangilar, "make-rectangilar"),
    (NativeId::MakePolar, "make-polar"),
    (NativeId::RealPart, "real-part"),
    (NativeId::ImagPart, "imag-part"),
    (NativeId::Magnitude, "magnitude"),
    (NativeId::Angle, "angle"),
    (NativeId::ExactToInexact, "exact->inexact"),
    (NativeId::InexactToExact, "inexact->exact"),
    (NativeId::NumberToString, "number->string"),
    (NativeId::StringToNumber, "string->number"),
    (NativeId::PairP, "pair?"),
    (NativeId::Cons, "cons"),
    (NativeId::Car, "car"),
    (NativeId::Cdr, "cdr"),
    (NativeId::SetCar, "set-car!"),
    (NativeId::SetCdr, "set-cdr!"),
    (NativeId::SymbolP, "symbol?"),
    (NativeId::SymbolToString, "symbol->string"),
    (NativeId::StringToSymbol, "string->symbol"),
    (NativeId::CharP, "char?"),
    (NativeId::CharEq, "char=?"),
    (NativeId::CharLt, "char<?"),
    (NativeId::CharGt, "char>?"),
    (NativeId::CharLe, "char<=?"),
    (NativeId::CharGe, "char>=?"),
    (NativeId::CharToInteger, "char->integer"),
    (NativeId::IntegerToChar, "integer->char"),
    (NativeId::MakeString, "make-string"),
    (NativeId::StringP, "string?"),
    (NativeId::StringLength, "string-length"),
    (NativeId::StringRef, "string-ref"),
    (NativeId::StringSet, "string-set!"),
    (NativeId::VectorP, "vector?"),
    (NativeId::MakeVector, "make-vector"),
    (NativeId::ListToVector, "list->vector"),
    (NativeId::VectorLength, "vector-length"),
    (NativeId::VectorRef, "vector-ref"),
    (NativeId::VectorSet, "vector-set!"),
    (NativeId::ProcedureP, "procedure?"),
    (
        NativeId::SchemeReportEnvironment,
        "scheme-report-environment",
    ),
    (NativeId::NullEnvironment, "null-environment"),
    (NativeId::InteractionEnvironment, "interaction-environment"),
    (NativeId::InputPortP, "input-port?"),
    (NativeId::OutputPortP, "output-port?"),
    (NativeId::CurrentInputPort, "current-input-port"),
    (NativeId::CurrentOutputPort, "current-output-port"),
    (NativeId::OpenInputFile, "open-input-file"),
    (NativeId::OpenOutputFile, "open-output-file"),
    (NativeId::CloseInputPort, "close-input-port"),
    (NativeId::CloseOutputPort, "close-output-port"),
    (NativeId::ReadChar, "read-char"),
    (NativeId::PeekChar, "peek-char"),
    (NativeId::EofObjectP, "eof-object?"),
    (NativeId::CharReadyP, "char-ready?"),
    (NativeId::WriteChar, "write-char"),
    (NativeId::Read, "read"),
    (NativeId::Write, "write"),
    (NativeId::Exception, "exception"),
    (NativeId::StringAppend, "string-append"),
    (NativeId::Reverse, "reverse"),
    (NativeId::Not, "not"),
    (NativeId::NullP, "null?"),
    (NativeId::List, "list"),
    (NativeId::Caar, "caar"),
    (NativeId::Cadr, "cadr"),
    (NativeId::Cdar, "cdar"),
    (NativeId::Cddr, "cddr"),
];

impl NativeId {
    /// Returns the retail Scheme binding name for this native procedure.
    #[must_use]
    pub const fn name(self) -> &'static str {
        BUILTIN_NATIVES[self as usize].1
    }
}

pub(crate) fn register_builtin_natives(vm: &mut ScriptVm, env: EnvId) {
    for &(id, name) in &BUILTIN_NATIVES {
        vm.env_define(env, name, Value::Native(id));
    }
}

fn require_arg1(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
) -> Option<Value> {
    if args.len() != 1 {
        vm.emit_message1(33, where_name, host);
        return None;
    }
    Some(args[0])
}

fn require_args2(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
) -> Option<(Value, Value)> {
    if args.len() != 2 {
        vm.emit_message1(33, where_name, host);
        return None;
    }
    Some((args[0], args[1]))
}

fn require_args3(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
) -> Option<(Value, Value, Value)> {
    if args.len() != 3 {
        vm.emit_message1(33, where_name, host);
        return None;
    }
    Some((args[0], args[1], args[2]))
}

/// Dispatches a retail built-in native call (`args` excludes the procedure slot).
pub(crate) fn apply_native(
    vm: &mut ScriptVm,
    id: NativeId,
    args: &[Value],
    host: &mut dyn ScriptHost,
) -> Value {
    match id {
        NativeId::InternalMacroExpand => {
            require_arg1(vm, args, "internal-macro-expand", host).unwrap_or(Value::Nil)
        }
        NativeId::EqvP => {
            let Some((a, b)) = require_args2(vm, args, "eqv?", host) else {
                return Value::Nil;
            };
            Value::Bool(vm.values_eqv(a, b))
        }
        NativeId::EqP => {
            let Some((a, b)) = require_args2(vm, args, "eq?", host) else {
                return Value::Nil;
            };
            Value::Bool(vm.values_eq(a, b))
        }
        NativeId::EqualP => {
            let Some((a, b)) = require_args2(vm, args, "equal?", host) else {
                return Value::Nil;
            };
            let (eq, ops) = vm.values_equal_budgeted(a, b, crate::vm::MAX_EQUAL_STEPS);
            if !vm.charge_steps(ops, host) {
                return Value::Nil;
            }
            Value::Bool(eq)
        }
        NativeId::NumberP => nat_pred(vm, args, "number?", host, |v| matches!(v, Value::Number(_))),
        NativeId::ComplexP => nat_pred(vm, args, "complex?", host, |v| {
            matches!(v, Value::Number(_))
        }),
        NativeId::RealP => nat_num_test(vm, args, "real?", host, |n| n.is_real()),
        NativeId::RationalP => nat_num_test(vm, args, "rational?", host, |n| n.is_real()),
        NativeId::IntegerP => nat_num_test(vm, args, "integer?", host, |_| false),
        NativeId::ExactP => nat_num_test(vm, args, "exact?", host, |n| !n.inexact),
        NativeId::InexactP => nat_num_test(vm, args, "inexact?", host, |n| n.inexact),
        NativeId::NumEq => nat_num_chain(args, NumberCmpOp::Ne),
        NativeId::NumLt => nat_num_chain(args, NumberCmpOp::Ge),
        NativeId::NumGt => nat_num_chain(args, NumberCmpOp::Le),
        NativeId::NumLe => nat_num_chain(args, NumberCmpOp::Gt),
        NativeId::NumGe => nat_num_chain(args, NumberCmpOp::Lt),
        NativeId::Plus => nat_arith(vm, args, "+", host, ScriptNumber::add, false, 0),
        NativeId::Minus => nat_arith(vm, args, "-", host, ScriptNumber::sub, true, 0),
        NativeId::Times => nat_arith(vm, args, "*", host, ScriptNumber::mul, false, 1),
        NativeId::Divide => nat_arith(vm, args, "/", host, ScriptNumber::div, true, 1),

        // 4 two-arg retail numeric stubs (`natives.cpp:1154-1157`)
        NativeId::Quotent | NativeId::Reminder | NativeId::Modulo | NativeId::Atan2 => {
            nat_stub2(vm, args, id.name(), host)
        }
        // 24 one-arg retail numeric stubs (`natives.cpp:1159-1182`)
        NativeId::Numerator
        | NativeId::Denominator
        | NativeId::Floor
        | NativeId::Ceiling
        | NativeId::Truncate
        | NativeId::Round
        | NativeId::Exp
        | NativeId::Log
        | NativeId::Sin
        | NativeId::Cos
        | NativeId::Tan
        | NativeId::Asin
        | NativeId::Acos
        | NativeId::Atan
        | NativeId::Sqrt
        | NativeId::Expt
        | NativeId::MakeRectangilar
        | NativeId::MakePolar
        | NativeId::RealPart
        | NativeId::ImagPart
        | NativeId::Magnitude
        | NativeId::Angle
        | NativeId::ExactToInexact
        | NativeId::InexactToExact => nat_stub1(vm, args, id.name(), host),

        NativeId::NumberToString => {
            let Some(v) = require_arg1(vm, args, "number->string", host) else {
                return Value::Nil;
            };
            if let Value::Number(n) = v {
                let text = n.format_script();
                Value::String(vm.alloc_string(text))
            } else {
                vm.emit_message2(15, "Number", "number->string", host);
                Value::Nil
            }
        }
        NativeId::StringToNumber => {
            let Some(v) = require_arg1(vm, args, "string->number", host) else {
                return Value::Nil;
            };
            if let Value::String(sid) = v {
                let cp1251 = encode_cp1251(&vm.strings[sid.0]);
                let mut diags = Vec::new();
                let (num, _) = parse_number_bytes_with(&cp1251, &mut |d| diags.push(d));
                for diag in &diags {
                    host.on_diagnostic(&VmDiagnostic::from_script_diagnostic(diag));
                }
                Value::Number(num)
            } else {
                vm.emit_message2(15, "String", "string->number", host);
                Value::Nil
            }
        }

        NativeId::PairP => nat_pred(vm, args, "pair?", host, |v| matches!(v, Value::Pair(_))),
        NativeId::Cons => {
            let Some((a, b)) = require_args2(vm, args, "cons", host) else {
                return Value::Nil;
            };
            Value::Pair(vm.alloc_pair(a, b))
        }
        NativeId::Car => nat_pair_part(vm, args, "car", host, true),
        NativeId::Cdr => nat_pair_part(vm, args, "cdr", host, false),
        NativeId::SetCar => nat_pair_set(vm, args, "set-car!", host, true),
        NativeId::SetCdr => nat_pair_set(vm, args, "set-cdr!", host, false),
        NativeId::Caar => nat_cxxr(vm, args, "caar", host, true, true),
        NativeId::Cadr => nat_cxxr(vm, args, "cadr", host, false, true),
        NativeId::Cdar => nat_cxxr(vm, args, "cdar", host, true, false),
        NativeId::Cddr => nat_cxxr(vm, args, "cddr", host, false, false),

        NativeId::SymbolP => nat_pred(vm, args, "symbol?", host, |v| matches!(v, Value::Symbol(_))),
        NativeId::SymbolToString => {
            let Some(v) = require_arg1(vm, args, "symbol->string", host) else {
                return Value::Nil;
            };
            if let Value::Symbol(sid) = v {
                let s = vm.symbols[sid.0].clone();
                Value::String(vm.alloc_string(s))
            } else {
                vm.emit_message2(15, "Identifier", "symbol->string", host);
                Value::Nil
            }
        }
        NativeId::StringToSymbol => {
            let Some(v) = require_arg1(vm, args, "string->symbol", host) else {
                return Value::Nil;
            };
            if let Value::String(sid) = v {
                let s = vm.strings[sid.0].clone();
                Value::Symbol(vm.alloc_symbol(s))
            } else {
                vm.emit_message2(15, "String", "string->symbol", host);
                Value::Nil
            }
        }

        NativeId::CharP => nat_pred(vm, args, "char?", host, |v| {
            matches!(v, Value::Char(_) | Value::Eof)
        }),
        NativeId::CharEq => nat_char_cmp(vm, args, "char=?", host, |a, b| a == b),
        NativeId::CharLt => nat_char_cmp(vm, args, "char<?", host, |a, b| a < b),
        NativeId::CharGt => nat_char_cmp(vm, args, "char>?", host, |a, b| a > b),
        NativeId::CharLe => nat_char_cmp(vm, args, "char<=?", host, |a, b| a <= b),
        NativeId::CharGe => nat_char_cmp(vm, args, "char>=?", host, |a, b| a >= b),
        NativeId::CharToInteger => {
            let Some(v) = require_arg1(vm, args, "char->integer", host) else {
                return Value::Nil;
            };
            match v {
                Value::Char(ch) => Value::Number(ScriptNumber::from_u32(u32::from(ch), false)),
                Value::Eof => Value::Number(ScriptNumber::from_i32(-1, false)),
                // Silent Nil on wrong type (matching `natives.cpp:1323`).
                _ => Value::Nil,
            }
        }
        NativeId::IntegerToChar => {
            let Some(v) = require_arg1(vm, args, "integer->char", host) else {
                return Value::Nil;
            };
            if let Value::Number(n) = v {
                let code = n.to_i32_trunc();
                if let Ok(u) = u32::try_from(code)
                    && let Some(ch) = char::from_u32(u)
                {
                    Value::Char(ch)
                } else {
                    Value::Nil
                }
            } else {
                // Silent Nil on wrong type (matching `natives.cpp:1342`).
                Value::Nil
            }
        }

        NativeId::MakeString => nat_make_string(vm, args, host),
        NativeId::StringP => nat_pred(vm, args, "string?", host, |v| matches!(v, Value::String(_))),
        NativeId::StringLength => {
            let Some(v) = require_arg1(vm, args, "string-length", host) else {
                return Value::Nil;
            };
            if let Value::String(sid) = v {
                let count = vm.strings[sid.0].chars().count() as u32;
                Value::Number(ScriptNumber::from_u32(count, false))
            } else {
                // Silent Nil on wrong type (`natives.cpp:1382`).
                Value::Nil
            }
        }
        NativeId::StringRef => {
            let Some((s_val, idx_val)) = require_args2(vm, args, "string-ref", host) else {
                return Value::Nil;
            };
            if let (Value::String(sid), Value::Number(n)) = (s_val, idx_val) {
                let idx = n.to_i32_trunc();
                if let Ok(i) = usize::try_from(idx)
                    && let Some(ch) = vm.strings[sid.0].chars().nth(i)
                {
                    return Value::Char(ch);
                }
                vm.emit_message1(23, "string-ref", host);
                Value::Nil
            } else {
                vm.emit_message1(10, "string-ref", host);
                Value::Nil
            }
        }
        NativeId::StringSet => {
            let Some((s_val, idx_val, ch_val)) = require_args3(vm, args, "string-set!", host)
            else {
                return Value::Nil;
            };
            if let (Value::String(sid), Value::Number(n), Value::Char(ch)) =
                (s_val, idx_val, ch_val)
            {
                let idx = n.to_i32_trunc();
                if let Ok(i) = usize::try_from(idx)
                    && let Some((byte_idx, old_ch)) = vm.strings[sid.0].char_indices().nth(i)
                {
                    let mut utf8_buf = [0u8; 4];
                    let replacement = ch.encode_utf8(&mut utf8_buf);
                    vm.strings[sid.0]
                        .replace_range(byte_idx..byte_idx + old_ch.len_utf8(), replacement);
                } else {
                    vm.emit_message1(23, "string-set!", host);
                }
            } else {
                vm.emit_message1(10, "string-set!", host);
            }
            Value::Nil
        }
        NativeId::StringAppend => {
            let Some((a, b)) = require_args2(vm, args, "string-append", host) else {
                return Value::Nil;
            };
            if let (Value::String(sa), Value::String(sb)) = (a, b) {
                let chars_a = vm.strings[sa.0].chars().count();
                let chars_b = vm.strings[sb.0].chars().count();
                let Some(total_chars) = chars_a.checked_add(chars_b) else {
                    vm.emit_message1(23, "string-append", host);
                    return Value::Nil;
                };
                if total_chars > MAX_CONTAINER_LEN {
                    vm.emit_message1(23, "string-append", host);
                    return Value::Nil;
                }
                if !vm.charge_steps(total_chars, host) {
                    return Value::Nil;
                }
                let mut combined =
                    String::with_capacity(vm.strings[sa.0].len() + vm.strings[sb.0].len());
                combined.push_str(&vm.strings[sa.0]);
                combined.push_str(&vm.strings[sb.0]);
                Value::String(vm.alloc_string(combined))
            } else {
                vm.emit_message1(10, "string-append", host);
                Value::Nil
            }
        }

        NativeId::VectorP => nat_pred(vm, args, "vector?", host, |v| matches!(v, Value::Vector(_))),
        NativeId::MakeVector => nat_make_vector(vm, args, host),
        NativeId::ListToVector => nat_list_to_vector(vm, args, host),
        NativeId::VectorLength => {
            let Some(v) = require_arg1(vm, args, "vector-length", host) else {
                return Value::Nil;
            };
            if let Value::Vector(vid) = v {
                let len = vm.vectors[vid.0].len() as u32;
                Value::Number(ScriptNumber::from_u32(len, false))
            } else {
                // Silent Nil on wrong type (`natives.cpp:1382`).
                Value::Nil
            }
        }
        NativeId::VectorRef => {
            let Some((v_val, idx_val)) = require_args2(vm, args, "vector-ref", host) else {
                return Value::Nil;
            };
            if let (Value::Vector(vid), Value::Number(n)) = (v_val, idx_val) {
                let idx = n.to_i32_trunc();
                if let Ok(i) = usize::try_from(idx)
                    && let Some(&elem) = vm.vectors[vid.0].get(i)
                {
                    return elem;
                }
                vm.emit_message1(23, "vector-ref", host);
                Value::Nil
            } else {
                vm.emit_message1(10, "vector-ref", host);
                Value::Nil
            }
        }
        NativeId::VectorSet => {
            // Retail `natives.cpp:1744,1761,1767` uses "vector-set" (without '!') in diagnostics.
            let Some((v_val, idx_val, elem)) = require_args3(vm, args, "vector-set", host) else {
                return Value::Nil;
            };
            if let (Value::Vector(vid), Value::Number(n)) = (v_val, idx_val) {
                let idx = n.to_i32_trunc();
                if let Ok(i) = usize::try_from(idx)
                    && i < vm.vectors[vid.0].len()
                {
                    vm.vectors[vid.0][i] = elem;
                } else {
                    vm.emit_message1(23, "vector-set", host);
                }
            } else {
                vm.emit_message1(10, "vector-set", host);
            }
            Value::Nil
        }

        NativeId::ProcedureP => nat_pred(vm, args, "procedure?", host, |v| {
            matches!(
                v,
                Value::Closure(_)
                    | Value::Native(_)
                    | Value::HostNative(_)
                    | Value::Continuation(_)
            )
        }),
        NativeId::SchemeReportEnvironment => Value::Env(vm.report_env),
        NativeId::NullEnvironment => Value::Env(vm.alloc_env(None)),
        NativeId::InteractionEnvironment => Value::Env(vm.interaction_env),

        NativeId::InputPortP => nat_port_mode(vm, args, "input-port?", host, PORT_MODE_INPUT),
        NativeId::OutputPortP => nat_port_mode(vm, args, "output-port?", host, PORT_MODE_OUTPUT),
        NativeId::CurrentInputPort => Value::Port(vm.stdin_port),
        NativeId::CurrentOutputPort => Value::Port(vm.stdout_port),
        NativeId::OpenInputFile => nat_open_file(vm, args, "open-input-file", host, true),
        NativeId::OpenOutputFile => nat_open_file(vm, args, "open-output-file", host, false),
        NativeId::CloseInputPort => nat_close_port(vm, args, "close-input-port", host),
        NativeId::CloseOutputPort => nat_close_port(vm, args, "close-output-port", host),
        NativeId::ReadChar => nat_port_get_char(vm, args, "read-char", host, false, false),
        NativeId::PeekChar => nat_port_get_char(vm, args, "peek-char", host, true, true),
        NativeId::EofObjectP => {
            let Some(v) = require_arg1(vm, args, "eof-object?", host) else {
                return Value::Nil;
            };
            // Retail `natives.cpp:1812-1818`: `#t` for EOF AND for any non-Char value.
            Value::Bool(!matches!(v, Value::Char(_)))
        }
        NativeId::CharReadyP => nat_char_ready(vm, args, host),
        NativeId::WriteChar => nat_write_char(vm, args, host),
        NativeId::Read => nat_read(vm, args, host),
        NativeId::Write => nat_write(vm, args, host),

        NativeId::Exception => {
            vm.exception_values = args.to_vec();
            vm.emit_message0(1, host);
            Value::Nil
        }
        NativeId::Reverse => nat_reverse(vm, args, host),
        NativeId::Not => nat_pred(vm, args, "not", host, |v| matches!(v, Value::Bool(false))),
        NativeId::NullP => nat_pred(vm, args, "null?", host, |v| matches!(v, Value::Nil)),
        NativeId::List => vm.make_list(args),
    }
}

fn nat_pred(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    pred: impl FnOnce(Value) -> bool,
) -> Value {
    let Some(v) = require_arg1(vm, args, where_name, host) else {
        return Value::Nil;
    };
    Value::Bool(pred(v))
}

fn nat_num_test(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    test: impl FnOnce(ScriptNumber) -> bool,
) -> Value {
    let Some(v) = require_arg1(vm, args, where_name, host) else {
        return Value::Nil;
    };
    match v {
        Value::Number(n) => Value::Bool(test(n)),
        _ => Value::Bool(false),
    }
}

fn nat_num_chain(args: &[Value], stop_op: NumberCmpOp) -> Value {
    if args.len() <= 1 {
        return Value::Bool(true);
    }
    for pair in args.windows(2) {
        let (Value::Number(a), Value::Number(b)) = (pair[0], pair[1]) else {
            return Value::Bool(false);
        };
        if a.cmp_op(b, stop_op) {
            return Value::Bool(false);
        }
    }
    Value::Bool(true)
}

fn nat_arith(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    op: fn(ScriptNumber, ScriptNumber) -> ScriptNumber,
    unary_apply: bool,
    start: i32,
) -> Value {
    let mut acc = ScriptNumber::from_i32(start, false);
    if args.is_empty() {
        return Value::Number(acc);
    }
    if args.len() == 1 {
        return if let Value::Number(n) = args[0] {
            if unary_apply {
                Value::Number(op(acc, n))
            } else {
                Value::Number(n)
            }
        } else {
            vm.emit_message2(15, "Number", where_name, host);
            Value::Number(acc)
        };
    }

    if let Value::Number(first) = args[0] {
        acc = first;
    } else {
        vm.emit_message2(15, "Number", where_name, host);
    }

    for &arg in &args[1..] {
        if let Value::Number(n) = arg {
            acc = op(acc, n);
        } else {
            vm.emit_message2(15, "Number", where_name, host);
        }
    }
    Value::Number(acc)
}

fn nat_stub1(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
) -> Value {
    let Some(v) = require_arg1(vm, args, where_name, host) else {
        return Value::Nil;
    };
    if !matches!(v, Value::Number(_)) {
        vm.emit_message2(15, "Number", where_name, host);
    }
    Value::Nil
}

fn nat_stub2(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
) -> Value {
    let Some((a, b)) = require_args2(vm, args, where_name, host) else {
        return Value::Nil;
    };
    if !matches!(a, Value::Number(_)) || !matches!(b, Value::Number(_)) {
        vm.emit_message2(15, "Number", where_name, host);
    }
    Value::Nil
}

fn nat_pair_part(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    is_car: bool,
) -> Value {
    let Some(v) = require_arg1(vm, args, where_name, host) else {
        return Value::Nil;
    };
    if let Value::Pair(pid) = v {
        let (car, cdr) = vm.pairs[pid.0];
        if is_car { car } else { cdr }
    } else {
        vm.emit_message2(15, "Pair", where_name, host);
        Value::Nil
    }
}

fn nat_pair_set(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    is_car: bool,
) -> Value {
    let Some((pair_val, elem)) = require_args2(vm, args, where_name, host) else {
        return Value::Nil;
    };
    if let Value::Pair(pid) = pair_val {
        if is_car {
            vm.pairs[pid.0].0 = elem;
        } else {
            vm.pairs[pid.0].1 = elem;
        }
    } else {
        vm.emit_message2(15, "Pair", where_name, host);
    }
    Value::Nil
}

fn nat_cxxr(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    first_car: bool,
    second_car: bool,
) -> Value {
    let Some(v) = require_arg1(vm, args, where_name, host) else {
        return Value::Nil;
    };
    if let Value::Pair(p1) = v {
        let mid = if first_car {
            vm.pairs[p1.0].0
        } else {
            vm.pairs[p1.0].1
        };
        if let Value::Pair(p2) = mid {
            return if second_car {
                vm.pairs[p2.0].0
            } else {
                vm.pairs[p2.0].1
            };
        }
    }
    vm.emit_message2(15, "Pair", where_name, host);
    Value::Nil
}

fn nat_char_cmp(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    cmp: impl FnOnce(i32, i32) -> bool,
) -> Value {
    let Some((a, b)) = require_args2(vm, args, where_name, host) else {
        return Value::Nil;
    };
    let to_code = |v: Value| match v {
        Value::Char(ch) => Some(u32::from(ch) as i32),
        Value::Eof => Some(-1),
        _ => None,
    };
    if let (Some(ca), Some(cb)) = (to_code(a), to_code(b)) {
        Value::Bool(cmp(ca, cb))
    } else {
        // Silent `#f` on non-char (matching `natives.cpp:1142`).
        Value::Bool(false)
    }
}

fn nat_make_string(vm: &mut ScriptVm, args: &[Value], host: &mut dyn ScriptHost) -> Value {
    if args.is_empty() {
        vm.emit_message1(33, "make-string", host);
        return Value::Nil;
    }
    let Value::Number(n) = args[0] else {
        vm.emit_message0(21, host);
        return Value::Nil;
    };
    if args.len() > 2 {
        vm.emit_message1(33, "make-string", host);
        return Value::Nil;
    }
    let fill = if args.len() == 2 {
        match args[1] {
            Value::Char(ch) => ch,
            _ => {
                vm.emit_error(2, 1, vm.type_name(args[1]), "Char", host);
                return Value::Nil;
            }
        }
    } else {
        ' '
    };
    let raw_len = n.to_i32_trunc();
    let Ok(len) = usize::try_from(raw_len) else {
        vm.emit_message1(23, "make-string", host);
        return Value::Nil;
    };
    if len > MAX_CONTAINER_LEN {
        vm.emit_message1(23, "make-string", host);
        return Value::Nil;
    }
    if !vm.charge_steps(len, host) {
        return Value::Nil;
    }
    let s: String = std::iter::repeat_n(fill, len).collect();
    Value::String(vm.alloc_string(s))
}

fn nat_make_vector(vm: &mut ScriptVm, args: &[Value], host: &mut dyn ScriptHost) -> Value {
    if args.is_empty() {
        vm.emit_message1(33, "make-vector", host);
        return Value::Nil;
    }
    let Value::Number(n) = args[0] else {
        vm.emit_message0(21, host);
        return Value::Nil;
    };
    if args.len() > 2 {
        vm.emit_message1(33, "make-vector", host);
        return Value::Nil;
    }
    let fill = if args.len() == 2 { args[1] } else { Value::Nil };
    let raw_len = n.to_i32_trunc();
    let Ok(len) = usize::try_from(raw_len) else {
        vm.emit_message1(23, "make-vector", host);
        return Value::Nil;
    };
    if len > MAX_CONTAINER_LEN {
        vm.emit_message1(23, "make-vector", host);
        return Value::Nil;
    }
    if !vm.charge_steps(len, host) {
        return Value::Nil;
    }
    Value::Vector(vm.alloc_vector(vec![fill; len]))
}

fn nat_list_to_vector(vm: &mut ScriptVm, args: &[Value], host: &mut dyn ScriptHost) -> Value {
    let Some(v) = require_arg1(vm, args, "list->vector", host) else {
        return Value::Nil;
    };
    // Retail `natives.cpp:1666` requires a pair head (rejecting `()` with message 21).
    if !matches!(v, Value::Pair(_)) {
        vm.emit_message1(21, "list->vector", host);
        return Value::Nil;
    }
    let mut elems = Vec::new();
    let mut cur = v;
    while cur != Value::Nil {
        if !vm.charge_steps(1, host) {
            return Value::Nil;
        }
        if let Value::Pair(pid) = cur {
            let (car, cdr) = vm.pairs[pid.0];
            elems.push(car);
            cur = cdr;
        } else {
            vm.emit_message1(17, "list->vector", host);
            return Value::Nil;
        }
    }
    Value::Vector(vm.alloc_vector(elems))
}

fn nat_port_mode(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    mask: u8,
) -> Value {
    let Some(v) = require_arg1(vm, args, where_name, host) else {
        return Value::Nil;
    };
    if let Value::Port(pid) = v {
        Value::Bool((vm.ports[pid.0].mode_mask & mask) != 0)
    } else {
        Value::Bool(false)
    }
}

fn nat_open_file(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    is_input: bool,
) -> Value {
    let Some(v) = require_arg1(vm, args, where_name, host) else {
        return Value::Nil;
    };
    let Value::String(sid) = v else {
        vm.emit_message2(15, "String", where_name, host);
        return Value::Nil;
    };
    let path = vm.strings[sid.0].clone();
    let open_res = if is_input {
        host.open_input_file(&path)
    } else {
        host.open_output_file(&path)
    };
    match open_res {
        Ok(handle) => {
            let (kind, mask) = if is_input {
                (PortKind::HostInput(handle), PORT_MODE_INPUT)
            } else {
                (PortKind::HostOutput(handle), PORT_MODE_OUTPUT)
            };
            Value::Port(vm.alloc_port(kind, mask))
        }
        Err(_) => {
            vm.emit_message1(8, &path, host);
            Value::Nil
        }
    }
}

fn nat_close_port(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
) -> Value {
    if let Some(Value::Port(pid)) = require_arg1(vm, args, where_name, host) {
        vm.port_close(pid, host);
    }
    Value::Nil
}

fn resolve_input_port(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    report_non_port: bool,
) -> Option<PortId> {
    if args.is_empty() {
        return Some(vm.stdin_port);
    }
    let v = require_arg1(vm, args, where_name, host)?;
    if let Value::Port(pid) = v {
        Some(pid)
    } else {
        if report_non_port {
            vm.emit_message2(15, "Port", where_name, host);
        }
        None
    }
}

fn nat_port_get_char(
    vm: &mut ScriptVm,
    args: &[Value],
    where_name: &str,
    host: &mut dyn ScriptHost,
    is_peek: bool,
    report_non_port: bool,
) -> Value {
    let Some(pid) = resolve_input_port(vm, args, where_name, host, report_non_port) else {
        return Value::Nil;
    };
    let byte = if is_peek {
        vm.port_peek_byte_raw(pid, host)
    } else {
        vm.port_read_byte_raw(pid, host)
    };
    match byte {
        Some(b) => Value::Char(cp1251_byte_to_char(b)),
        None => Value::Eof,
    }
}

fn nat_char_ready(vm: &mut ScriptVm, args: &[Value], host: &mut dyn ScriptHost) -> Value {
    let Some(pid) = resolve_input_port(vm, args, "char-ready?", host, false) else {
        return Value::Nil;
    };
    Value::Bool(vm.port_char_ready(pid, host))
}

fn nat_write_char(vm: &mut ScriptVm, args: &[Value], host: &mut dyn ScriptHost) -> Value {
    if args.is_empty() || args.len() > 2 {
        vm.emit_message1(33, "write-char", host);
        return Value::Nil;
    }
    let ch = match args[0] {
        Value::Char(c) => c,
        _ => {
            vm.emit_message2(15, "Char", "write-char", host);
            return Value::Nil;
        }
    };
    let pid = if args.len() == 2 {
        if let Value::Port(p) = args[1] {
            p
        } else {
            vm.emit_message2(15, "Port", "write-char", host);
            return Value::Nil;
        }
    } else {
        vm.stdout_port
    };
    let mut s = String::new();
    s.push(ch);
    let encoded = encode_cp1251(&s);
    vm.port_write_bytes(pid, &encoded, host);
    Value::Nil
}

fn nat_read(vm: &mut ScriptVm, args: &[Value], host: &mut dyn ScriptHost) -> Value {
    let Some(pid) = resolve_input_port(vm, args, "read", host, false) else {
        return Value::Nil;
    };
    vm.port_read_datum(pid, host)
}

fn nat_write(vm: &mut ScriptVm, args: &[Value], host: &mut dyn ScriptHost) -> Value {
    if args.is_empty() {
        vm.emit_message1(33, "write", host);
        return Value::Nil;
    }
    let val = args[0];
    let pid = if let Some(&Value::Port(p)) = args.get(1) {
        if args.len() != 2 {
            vm.emit_message1(33, "write", host);
            return Value::Nil;
        }
        p
    } else {
        // Retail `natives.cpp:1912-1928`: non-port 2nd arg falls back to `current-output-port`.
        vm.stdout_port
    };
    let bytes = vm.write_value_cp1251(val);
    vm.port_write_bytes(pid, &bytes, host);
    Value::Nil
}

fn nat_reverse(vm: &mut ScriptVm, args: &[Value], host: &mut dyn ScriptHost) -> Value {
    let Some(mut cur) = require_arg1(vm, args, "reverse", host) else {
        return Value::Nil;
    };
    let mut acc = Value::Nil;
    while cur != Value::Nil {
        if !vm.charge_steps(1, host) {
            return Value::Nil;
        }
        if let Value::Pair(pid) = cur {
            let (car, cdr) = vm.pairs[pid.0];
            let next = vm.alloc_pair(car, acc);
            acc = Value::Pair(next);
            cur = cdr;
        } else {
            // Retail copy-paste quirk (`natives.cpp:2690`): passes `"string-append"` to message 10.
            vm.emit_message1(10, "string-append", host);
            return Value::Nil;
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{NullHost, VfsHost};
    use crate::rng::encrypt_sdte_slice;
    use openkor_vfs::{MemoryVfs, Vfs};

    #[test]
    fn all_107_natives_are_registered_and_unique() {
        assert_eq!(BUILTIN_NATIVES.len(), 107);
        let vm = ScriptVm::new();
        for &(id, name) in &BUILTIN_NATIVES {
            assert_eq!(id.name(), name);
            assert_eq!(
                vm.env_lookup(vm.report_env(), name),
                Some(Value::Native(id)),
                "missing native {name}"
            );
            assert_eq!(
                vm.env_lookup(vm.interaction_env(), name),
                Some(Value::Native(id))
            );
        }
    }

    #[test]
    fn arithmetic_comparisons_predicates_and_28_retail_stubs() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // Variadic +, -, *, / including 0-arg and 1-arg retail edge cases
        assert_eq!(
            vm.eval_str("(+)", &mut host).unwrap(),
            Value::Number(ScriptNumber::from_i32(0, false))
        );
        assert_eq!(
            vm.eval_str("(-)", &mut host).unwrap(),
            Value::Number(ScriptNumber::from_i32(0, false))
        );
        assert_eq!(
            vm.eval_str("(*)", &mut host).unwrap(),
            Value::Number(ScriptNumber::from_i32(1, false))
        );
        assert_eq!(
            vm.eval_str("(/)", &mut host).unwrap(),
            Value::Number(ScriptNumber::from_i32(1, false))
        );
        assert_eq!(
            vm.eval_str("(- 5)", &mut host).unwrap(),
            Value::Number(ScriptNumber::from_i32(-5, false))
        );
        assert_eq!(
            vm.eval_str("(/ 4)", &mut host).unwrap(),
            Value::Number(ScriptNumber::new(0.25, 0.0, false))
        );

        // First-operand inexact polarity preserved (retail SchEmbd_Copy behavior)
        assert_eq!(
            vm.eval_str("(inexact? (+ #i1 2))", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(exact? (+ 1 #i2))", &mut host).unwrap(),
            Value::Bool(true)
        );

        // Complex arithmetic + number->string + string->number round-trip (fixes C++ &s bug)
        let cstr = vm
            .eval_str("(number->string (+ 3+4i 1-2i))", &mut host)
            .unwrap();
        assert_eq!(vm.write_value_utf8(cstr), " \"4@2\" ");
        let parsed = vm.eval_str("(string->number \"#i10\")", &mut host).unwrap();
        assert_eq!(parsed, Value::Number(ScriptNumber::new(10.0, 0.0, true)));

        // Comparisons: 0-arg, 1-arg (including non-number!), 2+ non-number -> #f without error
        assert_eq!(vm.eval_str("(=)", &mut host).unwrap(), Value::Bool(true));
        assert_eq!(
            vm.eval_str("(= \"x\")", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(< 1 2 3)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(<= 1 1 2)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(> 3 2 1)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(>= 3 3 1)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(= 1 \"x\")", &mut host).unwrap(),
            Value::Bool(false)
        );
        assert!(host.diagnostics().is_empty());

        // Retail predicates: integer? is ALWAYS #f for numbers; real?/rational? test is_real
        assert_eq!(
            vm.eval_str("(integer? 42)", &mut host).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            vm.eval_str("(real? 42)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(real? 1+2i)", &mut host).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            vm.eval_str("(complex? 1+2i)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(rational? 3/4)", &mut host).unwrap(),
            Value::Bool(true)
        );

        // 4 two-arg stubs and 24 one-arg stubs (including 1-arg expt/make-rectangilar/make-polar)
        for expr in [
            "(quotent 7 2)",
            "(reminder 7 2)",
            "(modulo 7 2)",
            "(atan2 1 2)",
            "(numerator 3)",
            "(denominator 3)",
            "(floor 3)",
            "(ceiling 3)",
            "(truncate 3)",
            "(round 3)",
            "(exp 1)",
            "(log 1)",
            "(sin 0)",
            "(cos 0)",
            "(tan 0)",
            "(asin 0)",
            "(acos 1)",
            "(atan 0)",
            "(sqrt 4)",
            "(expt 2)",
            "(make-rectangilar 1)",
            "(make-polar 1)",
            "(real-part 1)",
            "(imag-part 1)",
            "(magnitude 1)",
            "(angle 1)",
            "(exact->inexact 1)",
            "(inexact->exact 1)",
        ] {
            host.clear_diagnostics();
            let v = vm.eval_str(expr, &mut host).unwrap();
            assert_eq!(v, Value::Nil, "stub {expr} should return Nil");
            assert!(host.diagnostics().is_empty(), "stub {expr} errored");
        }
    }

    #[test]
    fn equivalence_pairs_lists_symbols_chars_strings_vectors_and_cp1251() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // eq? vs eqv? vs equal? on strings, symbols, pairs, vectors
        assert_eq!(
            vm.eval_str("(eq? \"abc\" \"abc\")", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(eqv? \"abc\" \"abc\")", &mut host).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            vm.eval_str("(equal? \"abc\" \"abc\")", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(eqv? 'Foo 'foo)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(equal? '(1 #(2 3)) '(1 #(2 3)))", &mut host)
                .unwrap(),
            Value::Bool(true)
        );

        // Pairs, mutators, cxr, reverse, list, null?, not
        let cxr = vm
            .eval_str(
                "(define p (cons (cons 1 2) (cons 3 4)))
                 (list (caar p) (cdar p) (cadr p) (cddr p))",
                &mut host,
            )
            .unwrap();
        assert_eq!(vm.write_value_utf8(cxr), "\r\n( 1  2  3  4 )");

        let mutated = vm
            .eval_str(
                "(define cell (cons 1 2))
                 (set-car! cell 10)
                 (set-cdr! cell 20)
                 cell",
                &mut host,
            )
            .unwrap();
        assert_eq!(vm.write_value_utf8(mutated), "\r\n( 10  .  20 )");

        let rev = vm.eval_str("(reverse '(1 2 3))", &mut host).unwrap();
        assert_eq!(vm.write_value_utf8(rev), "\r\n( 3  2  1 )");
        assert_eq!(
            vm.eval_str("(not #f)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(not '())", &mut host).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            vm.eval_str("(null? '())", &mut host).unwrap(),
            Value::Bool(true)
        );

        // Symbols and CP1251 UTF-8 strings / chars (indexed by char, not UTF-8 byte!)
        let sym_rt = vm
            .eval_str("(symbol->string (string->symbol \"Груз\"))", &mut host)
            .unwrap();
        assert_eq!(vm.write_value_utf8(sym_rt), " \"Груз\" ");
        assert_eq!(
            vm.eval_str("(string-length \"Привет\")", &mut host)
                .unwrap(),
            Value::Number(ScriptNumber::from_u32(6, false))
        );
        assert_eq!(
            vm.eval_str("(string-ref \"Привет\" 5)", &mut host).unwrap(),
            Value::Char('т')
        );
        let s_mut = vm
            .eval_str(
                "(define s (make-string 3 #\\А))
                 (string-set! s 1 #\\Я)
                 (string-append s \"!\")",
                &mut host,
            )
            .unwrap();
        assert_eq!(vm.write_value_utf8(s_mut), " \"АЯА!\" ");

        assert_eq!(
            vm.eval_str("(char->integer #\\A)", &mut host).unwrap(),
            Value::Number(ScriptNumber::from_u32(65, false))
        );
        assert_eq!(
            vm.eval_str("(integer->char 65)", &mut host).unwrap(),
            Value::Char('A')
        );
        assert_eq!(
            vm.eval_str("(char<? #\\A #\\B)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(char=? #\\A 65)", &mut host).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            vm.eval_str("(eof-object? 123)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(eof-object? #\\a)", &mut host).unwrap(),
            Value::Bool(false)
        );

        // Vectors + list->vector + procedure?
        let v_res = vm
            .eval_str(
                "(define v (make-vector 3 0))
                 (vector-set! v 1 99)
                 (list (vector? v) (vector-length v) (vector-ref v 1) (list->vector '(7 8)))",
                &mut host,
            )
            .unwrap();
        assert_eq!(vm.write_value_utf8(v_res), "\r\n( #t  3  99  #( 7  8 ) )");

        assert_eq!(
            vm.eval_str("(procedure? +)", &mut host).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(procedure? (lambda (x) x))", &mut host)
                .unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.eval_str("(procedure? if)", &mut host).unwrap(),
            Value::Bool(false)
        );
    }

    #[test]
    fn vfs_ports_same_line_read_and_sdte_and_write_and_custom_host_native() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("Data").unwrap();
        let plain_line = encode_cp1251("(truck \"грузовик\") (trailer \"прицеп\")X\n");
        vfs.write("Data/SameLine.sch", &plain_line).unwrap();
        vfs.write("Data/Cipher.sch", &encrypt_sdte_slice(&plain_line))
            .unwrap();

        struct CustomHost<'a> {
            inner: VfsHost<'a, MemoryVfs>,
        }
        impl ScriptHost for CustomHost<'_> {
            fn open_input_file(&mut self, path: &str) -> Result<u32, String> {
                self.inner.open_input_file(path)
            }
            fn open_output_file(&mut self, path: &str) -> Result<u32, String> {
                self.inner.open_output_file(path)
            }
            fn port_read_byte(&mut self, h: u32) -> Option<u8> {
                self.inner.port_read_byte(h)
            }
            fn port_write_bytes(&mut self, h: u32, b: &[u8]) {
                self.inner.port_write_bytes(h, b);
            }
            fn port_char_ready(&mut self, h: u32) -> bool {
                self.inner.port_char_ready(h)
            }
            fn port_close(&mut self, h: u32) {
                self.inner.port_close(h);
            }
            fn stdout_write_bytes(&mut self, b: &[u8]) {
                self.inner.stdout_write_bytes(b);
            }
            fn stderr_write_bytes(&mut self, b: &[u8]) {
                self.inner.stderr_write_bytes(b);
            }
            fn on_diagnostic(&mut self, d: &VmDiagnostic) {
                self.inner.on_diagnostic(d);
            }
            fn call_host_native(
                &mut self,
                proc_id: u32,
                _name: &str,
                args: &[Value],
                vm: &mut ScriptVm,
            ) -> Result<Value, String> {
                if proc_id == 42 {
                    let s = match args.first().copied() {
                        Some(Value::String(sid)) => format!("host:{}", vm.string(sid)),
                        _ => "host:none".to_string(),
                    };
                    Ok(Value::String(vm.alloc_string(s)))
                } else {
                    Err("unknown".to_string())
                }
            }
        }

        let mut vm = ScriptVm::new();
        vm.register_host_native("engine-echo", 42);
        let mut host = CustomHost {
            inner: VfsHost::new(&vfs),
        };

        // Interleaved same-line `(read p)` + `(read p)` + `(peek-char p)` + `(read-char p)` on SDTE file!
        let port_res = vm
            .eval_str(
                r#"(define p (open-input-file "data\\cipher.sch"))
                 (define is-in (input-port? p))
                 (define d1 (read p))
                 (define d2 (read p))
                 (define pk (peek-char p))
                 (define ch (read-char p))
                 (define nl (read-char p))
                 (define eof (eof-object? (read-char p)))
                 (close-input-port p)
                 (list is-in d1 d2 pk ch eof)"#,
                &mut host,
            )
            .unwrap();
        assert!(!vm.aborted());
        assert_eq!(
            vm.write_value_utf8(port_res),
            "\r\n( #t \r\n  ( truck  \"грузовик\" )\r\n  ( trailer  \"прицеп\" ) #\\X  #\\X  #t )"
        );

        // Output file write + write-char with CP1251 Cyrillic
        vm.eval_str(
            "(define op (open-output-file \"out/saved.sch\"))
             (write \"КамАЗ\" op)
             (write-char #\\! op)
             (close-output-port op)",
            &mut host,
        );
        assert!(!vm.aborted());
        assert_eq!(
            host.inner.output_file_utf8("out/saved.sch").as_deref(),
            Some(" \"КамАЗ\" !")
        );

        // Custom Stage 4 host native dispatch
        let echoed = vm.eval_str("(engine-echo \"Москва\")", &mut host).unwrap();
        assert_eq!(vm.write_value_utf8(echoed), " \"host:Москва\" ");
        assert_eq!(
            vm.eval_str("(procedure? engine-echo)", &mut host).unwrap(),
            Value::Bool(true)
        );
    }

    #[test]
    fn error_asymmetry_exception_and_make_vector_step_dos_protection() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // Silent Nil on wrong type (no diagnostics!)
        for expr in [
            "(char->integer 1)",
            "(integer->char \"x\")",
            "(integer->char -1)",
            "(string-length 1)",
            "(vector-length 1)",
            "(read 1)",
            "(read-char 1)",
            "(char-ready? 1)",
            "(close-input-port 1)",
        ] {
            host.clear_diagnostics();
            assert_eq!(vm.eval_str(expr, &mut host).unwrap(), Value::Nil);
            assert!(
                host.diagnostics().is_empty(),
                "expected silent Nil for {expr}"
            );
        }

        // peek-char reports message 15 on non-port (report = true in natives.cpp:1804)
        host.clear_diagnostics();
        let _ = vm.eval_str("(peek-char 1)", &mut host);
        assert!(vm.aborted());
        assert!(host.diagnostics().iter().any(|d| d.code == 15));

        // vector-set! uses "vector-set" in diagnostics; reverse improper list uses "string-append"
        host.clear_diagnostics();
        let _ = vm.eval_str("(vector-set! #(1) 5 2)", &mut host);
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.code == 23 && d.message.contains("vector-set"))
        );

        host.clear_diagnostics();
        let _ = vm.eval_str("(reverse '(1 . 2))", &mut host);
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.code == 10 && d.message.contains("string-append"))
        );

        // list->vector rejects empty list '() with message 21
        host.clear_diagnostics();
        let _ = vm.eval_str("(list->vector '())", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 21));

        // exception captures payload values and emits message 1
        host.clear_diagnostics();
        let _ = vm.eval_str("(exception 'boom 42)", &mut host);
        assert!(vm.aborted());
        assert_eq!(vm.exception_values().len(), 2);
        assert!(host.diagnostics().iter().any(|d| d.code == 1));

        // make-vector charges step budget to prevent memory-amplification DoS
        vm.set_max_steps(500);
        host.clear_diagnostics();
        let _ = vm.eval_str("(make-vector 1000 0)", &mut host);
        assert!(vm.aborted());
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.kind == crate::host::VmDiagnosticKind::RuntimeLimit)
        );

        // Finding 3: string-append doubling loop charges step budget & rejects OOM
        vm.set_max_steps(2000);
        host.clear_diagnostics();
        let _ = vm.eval_str(
            "(define (blow s n) (if (= n 0) s (blow (string-append s s) (- n 1))))
             (blow \"A\" 30)",
            &mut host,
        );
        assert!(vm.aborted());
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.kind == crate::host::VmDiagnosticKind::RuntimeLimit)
        );
        vm.set_max_steps(crate::vm::DEFAULT_MAX_STEPS);
    }

    #[test]
    fn native_io_mutator_eof_and_diagnostic_branches() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // write to stdout: 1-arg and retail non-port 2nd-arg fallback; 0-arg and >2-arg with port -> msg 33
        vm.eval_str("(write \"Привет\") (write 42 'not-a-port)", &mut host);
        assert!(!vm.aborted());
        assert_eq!(host.stdout_utf8(), " \"Привет\"  42 ");

        host.clear_diagnostics();
        let _ = vm.eval_str("(write)", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 33));
        host.clear_diagnostics();
        let _ = vm.eval_str("(write 1 (current-output-port) 2)", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 33));

        // write-char CP1251 to stdout + error paths (msg 33, msg 15)
        host.clear_output();
        vm.eval_str("(write-char #\\Я)", &mut host);
        assert_eq!(host.stdout_utf8(), "Я");
        host.clear_diagnostics();
        let _ = vm.eval_str("(write-char)", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 33));
        host.clear_diagnostics();
        let _ = vm.eval_str("(write-char 65)", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 15));
        host.clear_diagnostics();
        let _ = vm.eval_str("(write-char #\\A 123)", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 15));

        // open-input-file missing file (msg 8) and non-string arg (msg 15)
        host.clear_diagnostics();
        let _ = vm.eval_str("(open-input-file \"no-such-file.sch\")", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 8));
        host.clear_diagnostics();
        let _ = vm.eval_str("(open-input-file 42)", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 15));

        // make-string default space fill, wrong types, negative length, step cap
        let spaces = vm.eval_str("(make-string 3)", &mut host).unwrap();
        assert_eq!(vm.write_value_utf8(spaces), " \"   \" ");
        host.clear_diagnostics();
        let _ = vm.eval_str("(make-string \"bad\")", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 21));
        host.clear_diagnostics();
        let _ = vm.eval_str("(make-string 3 99)", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 2));
        host.clear_diagnostics();
        let _ = vm.eval_str("(make-string -2)", &mut host);
        assert!(host.diagnostics().iter().any(|d| d.code == 23));

        // string-ref / string-set! / vector-ref OOB (msg 23) and type errors (msg 10),
        // including in-place ASCII <-> multi-byte Cyrillic string-set! replacement (finding 5).
        let mixed = vm
            .eval_str(
                "(define ms (make-string 3 #\\A))
                 (string-set! ms 1 #\\Я)
                 (string-set! ms 1 #\\B)
                 ms",
                &mut host,
            )
            .unwrap();
        assert_eq!(vm.write_value_utf8(mixed), " \"ABA\" ");
        for (expr, code) in [
            ("(string-ref \"ab\" -1)", 23),
            ("(string-ref \"ab\" 2)", 23),
            ("(string-ref 1 0)", 10),
            ("(string-set! \"ab\" -1 #\\x)", 23),
            ("(string-set! \"ab\" 5 #\\x)", 23),
            ("(string-set! 1 0 #\\x)", 10),
            ("(vector-ref #(1 2) 2)", 23),
            ("(vector-ref 1 0)", 10),
        ] {
            host.clear_diagnostics();
            let _ = vm.eval_str(expr, &mut host);
            assert!(
                host.diagnostics().iter().any(|d| d.code == code),
                "expected code {code} for `{expr}`, got {:?}",
                host.diagnostics()
            );
        }

        // EOF char behavior (`char?`, `char->integer`, `char<?`)
        host.set_stdin(Vec::new());
        let eof_checks = vm
            .eval_str(
                "(define e (read-char))
                 (list (char? e) (eof-object? e) (char->integer e) (char<? e #\\A))",
                &mut host,
            )
            .unwrap();
        assert_eq!(vm.write_value_utf8(eof_checks), "\r\n( #t  #t  -1  #t )");

        // string->number diagnostic forwarding on malformed syntax
        host.clear_diagnostics();
        let _ = vm.eval_str("(string->number \"1e\")", &mut host);
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.kind == crate::host::VmDiagnosticKind::NumberSyntax)
        );
    }
}
