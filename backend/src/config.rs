use std::env;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub database_url: String,
    pub ml_service_url: String,
    pub dataset_path: String,
}

impl AppConfig {
    /// Resolve default/relative SQLite URL against the repository root so running from
    /// either `<repo_root>` or `<repo_root>/backend` points to the exact same database file.
    pub fn resolve_database_url(raw: Option<String>) -> String {
        let val = raw.unwrap_or_else(|| "sqlite://bess_optimizer.db?mode=rwc".to_string());
        if val.starts_with("sqlite::memory:") || !val.starts_with("sqlite://") {
            return val;
        }

        let without_prefix = &val["sqlite://".len()..];
        let (path_part, query_part) = match without_prefix.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (without_prefix, None),
        };

        let path_obj = PathBuf::from(path_part);
        if path_obj.is_absolute() {
            return val;
        }

        let clean_rel = path_part.trim_start_matches("./").trim_start_matches(".\\");
        if clean_rel.contains('/') || clean_rel.contains('\\') {
            return val;
        }

        let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let root_dir = if cwd.join("backend").join("Cargo.toml").exists() {
            cwd
        } else if cwd.join("Cargo.toml").exists() && cwd.join("..").join("data").exists() {
            cwd.parent().map(|p| p.to_path_buf()).unwrap_or(cwd)
        } else {
            cwd
        };

        let resolved = root_dir.join(clean_rel);
        let uri_path = resolved.to_string_lossy().replace('\\', "/");
        match query_part {
            Some(q) => format!("sqlite://{}?{}", uri_path, q),
            None => format!("sqlite://{}", uri_path),
        }
    }

    pub fn from_env() -> Self {
        dotenvy::dotenv().ok();

        let host = env::var("RUST_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = env::var("RUST_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(8230);
        let database_url = Self::resolve_database_url(env::var("DATABASE_URL").ok());
        let ml_service_url =
            env::var("ML_SERVICE_URL").unwrap_or_else(|_| "http://127.0.0.1:8231".to_string());
        let dataset_path = env::var("DATASET_PATH")
            .unwrap_or_else(|_| "data/datasets/caiso_hourly_benchmark_2024.csv".to_string());

        Self {
            host,
            port,
            database_url,
            ml_service_url,
            dataset_path,
        }
    }
}
