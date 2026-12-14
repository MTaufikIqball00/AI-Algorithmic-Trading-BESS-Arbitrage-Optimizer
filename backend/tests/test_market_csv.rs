use backend::api::market::{
    resolve_active_dataset_path_in_dir, serialize_normalized_market_csv,
};
use backend::models::market::MarketPoint;

#[test]
fn test_serialize_normalized_market_csv_outputs_canonical_headers() {
    let minimal_csv = "timestamp,price_actual\n2024-07-01T00:00:00Z,42.5\n2024-07-01T01:00:00Z,38.0\n";
    let mut rdr = csv::Reader::from_reader(minimal_csv.as_bytes());
    let mut points = Vec::new();
    for res in rdr.deserialize::<MarketPoint>() {
        let mut pt = res.expect("Should parse minimal CSV");
        if pt.price_day_ahead == 0.0 && pt.price_actual != 0.0 {
            pt.price_day_ahead = pt.price_actual;
        }
        points.push(pt);
    }

    let normalized =
        serialize_normalized_market_csv(&points).expect("Should serialize normalized CSV");
    let first_line = normalized.lines().next().unwrap_or("");
    assert_eq!(
        first_line,
        "timestamp,market_id,price_actual,price_day_ahead,system_load_mw,solar_gen_mw,wind_gen_mw,temperature_c,data_quality"
    );
    assert!(normalized.contains("CUSTOM_IMPORT,42.5,42.5"));
    assert!(normalized.contains("CUSTOM_IMPORT,38.0,38.0"));
}

#[test]
fn test_resolve_active_dataset_path_in_dir_falls_back_to_caiso() {
    let temp_dir = std::env::temp_dir().join("bess_market_path_fallback_test");
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();

    // Neither active nor caiso present -> default fallback string
    let missing = resolve_active_dataset_path_in_dir(&temp_dir);
    assert_eq!(missing, "data/datasets/caiso_hourly_benchmark_2024.csv");

    // Only benchmark present -> falls back to benchmark file
    let caiso_file = temp_dir.join("caiso_hourly_benchmark_2024.csv");
    std::fs::write(&caiso_file, "timestamp,price_actual\n").unwrap();
    let resolved_caiso = resolve_active_dataset_path_in_dir(&temp_dir);
    assert!(resolved_caiso.contains("caiso_hourly_benchmark_2024.csv"));

    // Active dataset present -> takes priority over benchmark
    let active_file = temp_dir.join("active_market_dataset.csv");
    std::fs::write(&active_file, "timestamp,price_actual\n").unwrap();
    let resolved_active = resolve_active_dataset_path_in_dir(&temp_dir);
    assert!(resolved_active.contains("active_market_dataset.csv"));

    let _ = std::fs::remove_dir_all(&temp_dir);
}
