// Copyright (c) 2026 Tim Molteno <tim@elec.ac.nz>
//
// Licensed under the MIT license.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    prost_build::Config::new()
        .compile_protos(
            &[
                "proto/tart_raw_data.proto",
                "proto/tart_dsp_data.proto",
                "proto/visibility.proto",
            ],
            &["proto/"],
        )?;
    Ok(())
}
