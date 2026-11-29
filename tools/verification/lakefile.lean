import Lake
open Lake DSL

private def verificationCache : System.FilePath :=
  (run_io do
    if let some cache ← IO.getEnv "FCS_LEAN_CACHE" then
      return some ⟨cache⟩
    if System.Platform.isWindows then
      return none
    let some home ← IO.getEnv "HOME" | throw (IO.userError "Set FCS_LEAN_CACHE to the verification cache directory")
    return some (System.FilePath.mk home / ".cache" / "fcs-lean-pilot")).getD
    (__dir__ / ".." / ".." / "target" / "lean-verification")

private def aeneasBackend := verificationCache / "aeneas" / "backends" / "lean"

package fcsVerification where
  packagesDir := aeneasBackend / ".lake" / "packages"
  moreLeanArgs := #["-DwarningAsError=true"]

require aeneas from aeneasBackend

-- check.sh translates production Rust into this source directory.
lean_lib CropRegion where
  srcDir := verificationCache / "project"

@[default_target]
lean_lib VerificationProofs where
  -- These proofs and the generated model use Lean's traditional imports.
  allowNonModules := true
  roots := #[`Proofs, `TensorProofs, `LayoutProofs, `RowsProofs, `PartitionProofs,
    `GeometryProofs, `TransformProofs, `GpuProofs, `ShapeProofs, `ByteProofs,
    `CopyProofs, `HeadProofs, `BufferProofs, `GraphProofs, `GreedyProofs, `ClaimProofs]
