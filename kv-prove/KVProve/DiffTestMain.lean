import KVProve.DiffTest

def main (args : List String) : IO UInt32 :=
  match args with
  | [] => KVProve.DiffTest.runDiffTests
  | ["--json", path] => KVProve.DiffTest.runDiffTestsFromJsonFile path
  | _ => do
    IO.eprintln "Usage: kv-prove-diff [--json <path>]"
    return 1
