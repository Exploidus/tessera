#![no_main]
use libfuzzer_sys::fuzz_target;
use tessera_gpu::weights::{GgufFile, SafetensorsFile};

fuzz_target!(|data: &[u8]| {
    let _ = SafetensorsFile::from_bytes(data.to_vec());
    let _ = GgufFile::from_bytes(data.to_vec());
});
