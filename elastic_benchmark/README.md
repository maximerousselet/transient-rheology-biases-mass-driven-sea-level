# Elastic Love number benchmark

These nine text files are the reference inputs for ALNA's elastic integration comparison. They are
scientific inputs owned by the workspace repository, rather than generated ALNA outputs. Cloning
this workspace supplies the exact benchmark; no external data download is needed. The original file
headers identify A. Michel's code, computation dates, the PREM elastic Earth model, and the
infinite-frequency elastic setting. Those headers and all numerical values are preserved. Files
beginning with `LLN`, `SLN`, and `PLN` contain load, shear, and potential responses. Suffixes `H`,
`L`, and `K` identify their components. ALNA loads them into an array with shape
`(number_of_degrees, 3, 3)` in that order.

ALNA locates this directory relative to its installed source, independently of the launch directory.
The reference files are read only; scientific results remain under the configured `common_data`.
