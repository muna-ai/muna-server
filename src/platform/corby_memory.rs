/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

#[cfg(any(target_os = "linux", test))]
use std::{
    io,
    path::{Component, Path},
};

pub(crate) fn default_corby_host_memory_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        match available_bytes(|path| std::fs::read_to_string(path)) {
            Ok(available) => {
                let budget = arena_budget(available);
                tracing::info!(
                    available_host_bytes = available,
                    host_memory_limit_bytes = budget,
                    "sized Corby host arena"
                );
                budget
            }
            Err(error) => {
                tracing::warn!(%error, "could not size Corby host arena");
                0
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

#[cfg(any(target_os = "linux", test))]
fn arena_budget(available: u64) -> u64 {
    // Corby pins the backing upfront. Leave room for later model loads.
    const GIB: u64 = 1024 * 1024 * 1024;
    available.saturating_sub((10 * GIB).max(available / 4))
}

#[cfg(any(target_os = "linux", test))]
fn available_bytes(read: impl Fn(&Path) -> io::Result<String>) -> io::Result<u64> {
    let meminfo = read(Path::new("/proc/meminfo"))?;
    let mut available = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|value| value.trim().strip_suffix("kB")?.trim().parse::<u64>().ok())
        .and_then(|kb| kb.checked_mul(1024))
        .ok_or_else(|| io::Error::other("missing or invalid MemAvailable"))?;

    let membership = read(Path::new("/proc/self/cgroup"))?;
    let mounts = read(Path::new("/proc/self/mountinfo"))?;
    for line in membership.lines() {
        let mut fields = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(group)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let (filesystem, limit_file, usage_file) = if id == "0" && controllers.is_empty() {
            ("cgroup2", "memory.max", "memory.current")
        } else if controllers.split(',').any(|name| name == "memory") {
            ("cgroup", "memory.limit_in_bytes", "memory.usage_in_bytes")
        } else {
            continue;
        };

        let group = Path::new(group.trim_start_matches('/'));
        if group
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
        {
            return Err(io::Error::other("unexpected cgroup membership path"));
        }
        let mut found = false;
        for line in mounts.lines() {
            let Some((mount, superblock)) = line.split_once(" - ") else {
                continue;
            };
            let mut super_fields = superblock.split_whitespace();
            if super_fields.next() != Some(filesystem) {
                continue;
            }
            if filesystem == "cgroup"
                && !super_fields
                    .nth(1)
                    .is_some_and(|options| options.split(',').any(|name| name == "memory"))
            {
                continue;
            }
            let mut mount_fields = mount.split_whitespace().skip(3);
            let (Some(root), Some(point)) = (mount_fields.next(), mount_fields.next()) else {
                continue;
            };
            let root = unescape_mount_path(root);
            let point = unescape_mount_path(point);
            let point = Path::new(&point);
            let relative = match group.strip_prefix(root.trim_start_matches('/')) {
                Ok(relative) => relative,
                // A cgroup namespace can report its root as "/" even when the
                // mount root is a delegated subtree of the host hierarchy.
                Err(_) if group.as_os_str().is_empty() => group,
                Err(_) => continue,
            };
            found = true;
            let directory = point.join(relative);
            for ancestor in directory
                .ancestors()
                .take_while(|path| path.starts_with(point))
            {
                let limit = match read(&ancestor.join(limit_file)) {
                    Ok(limit) => limit,
                    Err(error)
                        if filesystem == "cgroup2" && error.kind() == io::ErrorKind::NotFound =>
                    {
                        continue
                    }
                    Err(error) => return Err(error),
                };
                if limit.trim() == "max" {
                    continue;
                }
                let limit = limit.trim().parse::<u64>().map_err(io::Error::other)?;
                let usage = read(&ancestor.join(usage_file))?;
                let usage = usage.trim().parse::<u64>().map_err(io::Error::other)?;
                available = available.min(limit.saturating_sub(usage));
            }
        }
        if !found {
            return Err(io::Error::other("could not locate cgroup memory hierarchy"));
        }
    }
    Ok(available)
}

#[cfg(any(target_os = "linux", test))]
fn unescape_mount_path(path: &str) -> String {
    path.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_from_tightest_ancestor_and_reserves_headroom() {
        let files = [
            ("/proc/meminfo", "MemAvailable: 134217728 kB"),
            ("/proc/self/cgroup", "0::/work/server"),
            (
                "/proc/self/mountinfo",
                "36 25 0:32 / /sys/fs/cgroup rw - cgroup2 cgroup rw",
            ),
            ("/sys/fs/cgroup/work/server/memory.max", "max"),
            ("/sys/fs/cgroup/work/memory.max", "68719476736"),
            ("/sys/fs/cgroup/work/memory.current", "17179869184"),
        ];
        let available = available_bytes(|path| {
            files
                .iter()
                .find(|(name, _)| path == Path::new(name))
                .map(|(_, contents)| (*contents).to_string())
                .ok_or_else(|| io::ErrorKind::NotFound.into())
        })
        .unwrap();

        let gib = 1024 * 1024 * 1024;
        assert_eq!(available, 48 * gib);
        assert_eq!(arena_budget(available), 36 * gib);
        assert_eq!(arena_budget(14 * gib), 4 * gib);
        assert_eq!(arena_budget(8 * gib), 0);
    }

    #[test]
    fn reads_cgroup_v1_memory_controller_at_delegated_mount() {
        let files = [
            ("/proc/meminfo", "MemAvailable: 67108864 kB"),
            (
                "/proc/self/cgroup",
                "5:cpu:/worker\n7:memory:/tenant/worker",
            ),
            (
                "/proc/self/mountinfo",
                "36 25 0:32 /tenant /memory rw - cgroup cgroup rw,memory",
            ),
            ("/memory/worker/memory.limit_in_bytes", "42949672960"),
            ("/memory/worker/memory.usage_in_bytes", "1073741824"),
            ("/memory/memory.limit_in_bytes", "34359738368"),
            ("/memory/memory.usage_in_bytes", "4294967296"),
        ];
        let available = available_bytes(|path| {
            files
                .iter()
                .find(|(name, _)| path == Path::new(name))
                .map(|(_, contents)| (*contents).to_string())
                .ok_or_else(|| io::ErrorKind::NotFound.into())
        })
        .unwrap();
        assert_eq!(available, 28 * 1024 * 1024 * 1024);
    }
}
