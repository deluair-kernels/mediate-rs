use super::{BTreeMap, JsonValue, MediateError, Result};

fn missing(s: &str) -> bool {
    matches!(s, "" | ".")
        || ["nan", "na", "null", "n/a"]
            .iter()
            .any(|x| s.eq_ignore_ascii_case(x))
        || (s.len() == 2 && s.starts_with('.') && s.as_bytes()[1].is_ascii_lowercase())
}

pub fn columns(path: &str, names: &[&str]) -> Result<Vec<Vec<f64>>> {
    if matches!(names.len(), 3..=5) {
        let raw = std::fs::read_to_string(path)?;
        let columns = match names.len() {
            3 => plain::<3>(&raw, names),
            4 => plain::<4>(&raw, names),
            _ => plain::<5>(&raw, names),
        };
        if let Some(cols) = columns {
            return Ok(cols);
        }
    }
    let err = |e: csv::Error| MediateError::ParseError(e.to_string());
    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::Headers)
        .from_path(path)
        .map_err(err)?;
    let headers = reader.headers().map_err(err)?;
    let mut idx = Vec::new();
    for &name in names {
        if name.is_empty() || headers.iter().filter(|&h| h == name).count() != 1 {
            return Err(MediateError::InvalidInput(format!(
                "missing or ambiguous CSV header '{name}'"
            )));
        }
        idx.push(
            headers
                .iter()
                .position(|h| h == name)
                .ok_or_else(|| MediateError::InvalidInput(name.into()))?,
        );
    }
    let mut result = vec![Vec::new(); names.len()];
    let mut row = csv::StringRecord::new();
    let mut values = vec![0.0; names.len()];
    let mut dropped = 0;
    let mut line = 1;
    while reader.read_record(&mut row).map_err(err)? {
        line += 1;
        let mut omit = false;
        for (k, &i) in idx.iter().enumerate() {
            let s = row[i].trim();
            if missing(s) {
                omit = true;
                continue;
            }
            values[k] = s
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    MediateError::ParseError(format!(
                        "invalid value in record {line}, column '{}'",
                        names[k]
                    ))
                })?;
        }
        if omit {
            dropped += 1;
            continue;
        }
        for (col, &v) in result.iter_mut().zip(&values) {
            col.push(v);
        }
    }
    if dropped > 0 {
        eprintln!("omitted {dropped} incomplete records");
    }
    Ok(result)
}

pub fn request(cols: Vec<Vec<f64>>, keys: &[&str], opts: JsonValue) -> Result<JsonValue> {
    if !matches!(opts, JsonValue::Object(_)) {
        return Err(MediateError::InvalidInput(
            "options must be a JSON object".into(),
        ));
    }
    let mut data = BTreeMap::new();
    let mut iter = cols.into_iter();
    for &key in keys {
        let col = iter
            .next()
            .ok_or_else(|| MediateError::InvalidInput("too few CSV columns".into()))?;
        data.insert(
            key.into(),
            JsonValue::Array(col.into_iter().map(JsonValue::Number).collect()),
        );
    }
    let x: Vec<_> = iter.collect();
    if !x.is_empty() {
        let mut flat = Vec::with_capacity(x[0].len() * x.len());
        for i in 0..x[0].len() {
            flat.extend(x.iter().map(|col| JsonValue::Number(col[i])));
        }
        data.insert("p_x".into(), JsonValue::Number(x.len() as f64));
        data.insert("x".into(), JsonValue::Array(flat));
    }
    Ok(JsonValue::Object(BTreeMap::from([
        ("data".into(), JsonValue::Object(data)),
        ("options".into(), opts),
    ])))
}

fn absent(v: &JsonValue) -> bool {
    matches!(v, JsonValue::Null) || matches!(v,JsonValue::String(s) if missing(s))
}

// Keep weights, event flags, cluster IDs and flat or nested X aligned.
pub fn complete_cases(root: &mut JsonValue) -> Result<()> {
    let JsonValue::Object(map) = root else {
        return Ok(());
    };
    let data = match map.get_mut("data") {
        Some(JsonValue::Object(obj)) => obj,
        Some(_) => return Err(MediateError::InvalidInput("expected data object".into())),
        None => map,
    };
    let Some(JsonValue::Array(y)) = data.get("y") else {
        return Ok(());
    };
    let n = y.len();
    let mut keep = vec![true; n];
    let keys = [
        "y", "m", "m1", "m2", "t", "x", "event", "weights", "clusters",
    ];
    let mut widths = [1; 8];
    for (i, key) in keys.iter().enumerate() {
        let Some(JsonValue::Array(col)) = data.get(*key) else {
            continue;
        };
        if *key == "x" {
            if col.is_empty() {
                continue;
            }
            if !matches!(col[0], JsonValue::Array(_)) {
                widths[i] = data.get("p_x").and_then(JsonValue::as_usize).unwrap_or(1);
            }
        }
        if widths[i] == 0 || n.checked_mul(widths[i]) != Some(col.len()) {
            return Err(MediateError::DimensionMismatch(format!(
                "invalid length for {key}"
            )));
        }
        for (k, row) in keep.iter_mut().zip(col.chunks_exact(widths[i])) {
            *k &= !row
                .iter()
                .any(|v| absent(v) || matches!(v,JsonValue::Array(xs) if xs.iter().any(absent)));
        }
    }
    let omitted = keep.iter().filter(|&&v| !v).count();
    if omitted > 0 {
        for (key, width) in keys.into_iter().zip(widths) {
            if let Some(JsonValue::Array(col)) = data.get_mut(key) {
                let mut i = 0;
                col.retain(|_| {
                    let k = keep[i / width];
                    i += 1;
                    k
                });
            }
        }
        eprintln!("omitted {omitted} incomplete records");
    }
    Ok(())
}

// For plain numeric files in requested column order, decode independent line
// ranges directly into column buffers. Fall back to the CSV reader for quotes,
// missing fields, reordered columns, or errors requiring a record number.
fn plain<const N: usize>(text: &str, names: &[&str]) -> Option<Vec<Vec<f64>>> {
    let (header, body) = text.split_once('\n')?;
    if !header
        .trim_end_matches('\r')
        .split(',')
        .eq(names.iter().copied())
        || body.contains('"')
    {
        return None;
    }
    let workers = if body.len() < 512 * 1024 {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |v| v.get().min(8))
    };
    let parse = |block: &str| -> Option<[Vec<f64>; N]> {
        let mut cols: [Vec<f64>; N] =
            std::array::from_fn(|_| Vec::with_capacity(block.len() / (6 * N)));
        for line in block.lines() {
            if line.is_empty() {
                continue;
            }
            let mut fields = line.split(',');
            for col in &mut cols {
                let v = fields.next()?.trim_ascii().parse::<f64>().ok()?;
                if !v.is_finite() {
                    return None;
                }
                col.push(v);
            }
            if fields.next().is_some() {
                return None;
            }
        }
        Some(cols)
    };
    if workers == 1 {
        return Some(Vec::from(parse(body)?));
    }
    std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        let mut start = 0;
        for k in 1..=workers {
            let offset = body.len() * k / workers;
            let end = body.as_bytes()[offset..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(body.len(), |i| offset + i + 1);
            let part = &body[start..end];
            jobs.push(scope.spawn(move || parse(part)));
            start = end;
        }
        let blocks = jobs
            .into_iter()
            .map(|job| job.join().ok().flatten())
            .collect::<Option<Vec<_>>>()?;
        let n = blocks.iter().map(|cols| cols[0].len()).sum();
        let mut out: Vec<_> = (0..N).map(|_| Vec::with_capacity(n)).collect();
        for cols in blocks {
            for (dst, src) in out.iter_mut().zip(cols) {
                dst.extend(src);
            }
        }
        Some(out)
    })
}
