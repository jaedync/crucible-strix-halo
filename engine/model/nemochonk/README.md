# NemoChonk Nano

This module defines the Nano Preview checkpoint, text model, MTP head and device operations.
The host and HIP builds use the same forward schedule. The FFI layer manages requests, sampling and rollback.

See [the design](../../../docs/NEMOCHONK_DESIGN.md) for the tensor layout and the numerical contract.
