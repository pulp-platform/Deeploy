# SoCDAML Part III - Student skeletons for `iLeakyReLU`

These files are your starting points for the Part III lab. Each one
contains the surrounding boilerplate; the conceptually interesting
parts are marked with `TODO(student)` comments and short hints.

| File | What's in it | What to do |
|------|--------------|------------|
| `generate.py` | Complete ONNX + golden-value generator | Run it (Step 1) |
| `iLeakyReLU.h` | Complete kernel header | Copy to `TargetLibraries/PULPOpen/inc/kernel/` (Step 3) |
| `iLeakyReLU.c` | Multi-core chunking provided; inner loop TODO | Fill the TODO, copy to `TargetLibraries/PULPOpen/src/` (Step 3) |
| `iLeakyReLU_simd.c` | SIMD chunking and the vector load provided; packed shift, max and store are TODO | Fill in Step 6b after the scalar works |
| `iLeakyReLUParser.py` | `parse_node` and `parse_node_ctxt` are TODO | Fill in, paste class into `deeploy/targets/pulpopen/parsers.py` (Step 2) |
| `i_leaky_relu_template.py` | Mako template body is TODO | Fill in, copy to `deeploy/targets/pulpopen/templates/` (Step 4) |
| `i_leaky_relu_tile_constraint.py` | Inherits `UnaryTileConstraint`; performance constraint TODO | Fill in (Step 5 + Step 6a), copy to `deeploy/targets/pulpopen/tile_constraints/` |

The `docs/tutorials/introduction.md` ("Adding a New Operator")
walks through the six steps in order and includes collapsed solutions to
peek at when you're stuck.

If you really need the answer key, look in
`Deeploy/Tutorials/PartIII_solution/iLeakyReLU/`, but try the lab
first; you'll learn far more.
