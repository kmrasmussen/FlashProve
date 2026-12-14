import Fmt.Blake2bFast
import Fmt.FieldEFast
import FastField

open Fmt

def benchMul (label : String) (fn : Fld → Ext3 → Ext3 → Ext3) (n : Nat) : IO Unit := do
  let f := Fld.two
  let step : Ext3 := (0x123456789abcdef0, 0xfedcba9876543210, 0x0f1e2d3c4b5a6978)
  let mut acc : Ext3 := (1, 2, 3)
  let t0 ← IO.monoNanosNow
  for _ in [0:n] do
    acc := fn f acc step
  let t1 ← IO.monoNanosNow
  let dtMs := (t1 - t0).toFloat / 1e6
  let nsPer := (t1 - t0).toFloat / n.toFloat
  IO.println s!"{label}: {n} ops in {dtMs} ms ({nsPer} ns/op) [sink={acc.1}]"

def benchBlake (label : String) (msgLen : Nat) (n : Nat) : IO Unit := do
  let salt := ByteArray.mk (Array.replicate 16 0x11)
  let pers := ByteArray.mk (Array.replicate 16 0x22)
  let mut msg := ByteArray.mk (Array.replicate msgLen 0x33)
  let mut sink : UInt8 := 0
  let t0 ← IO.monoNanosNow
  for i in [0:n] do
    msg := msg.set! 0 (i.toUInt8)
    let d := blake2bF 32 salt pers msg
    sink := sink ^^^ d.get! 0
  let t1 ← IO.monoNanosNow
  let dtMs := (t1 - t0).toFloat / 1e6
  let usPer := (t1 - t0).toFloat / (n.toFloat * 1e3)
  let mbPerSec := (msgLen.toFloat * n.toFloat) / ((t1 - t0).toFloat / 1e9) / 1e6
  IO.println s!"{label}: {n} x {msgLen}B in {dtMs} ms ({usPer} us/hash, {mbPerSec} MB/s) [sink={sink}]"

def main : IO Unit := do
  IO.println "=== FlashProve Mathlib-free Lean Core Microbenchmark (aarch64) ==="
  benchMul "Fld.mulE    (naive 17 reds)" Fld.mulE  200000
  benchMul "Fld.mulEF   (3 reds, Nat) " Fld.mulEF 200000
  benchMul "FastField.mulEU64 (UInt64)" (fun _ a b => FastField.mulEU64 a b) 2000000
  benchBlake "blake2bF (64B Merkle) " 64   10000
  benchBlake "blake2bF (1024B msg)  " 1024 2000
