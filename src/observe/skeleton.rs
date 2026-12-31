use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::WindowSnapshot;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkeletonNode {
    pub key: String,
    pub role: String,
    pub name: String,
    pub value: String,
    pub pos: [i32; 2],
    pub focused: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkeletonDelta {
    pub window_changed: bool,
    pub added: Vec<SkeletonNode>,
    pub removed: Vec<String>,
    pub changed: Vec<SkeletonNode>,
    pub unchanged_count: usize,
}

impl SkeletonDelta {
    pub fn is_empty(&self) -> bool {
        !self.window_changed
            && self.added.is_empty()
            && self.removed.is_empty()
            && self.changed.is_empty()
    }

    pub fn summary_line(&self) -> String {
        let win_tag = if self.window_changed { " [nova janela]" } else { "" };
        format!(
            "delta=+{} / -{} / ~{} (iguais={}){}",
            self.added.len(),
            self.removed.len(),
            self.changed.len(),
            self.unchanged_count,
            win_tag
        )
    }
}

#[derive(Debug, Default)]
pub struct SkeletonTracker {
    last_title: String,
    last_process: String,
    last_nodes: BTreeMap<String, SkeletonNode>,
    initialized: bool,
}

impl SkeletonTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn diff_and_update(&mut self, snap: &WindowSnapshot) -> SkeletonDelta {
        let sw = snap.screen_w.max(1) as f64;
        let sh = snap.screen_h.max(1) as f64;
        let mut cur_nodes = BTreeMap::new();
        for e in &snap.elements {
            let (cx, cy) = e.rect.center();
            let node = SkeletonNode {
                key: e.key.clone(),
                role: e.role.clone(),
                name: e.name.clone(),
                value: e.value.clone(),
                pos: [
                    ((cx as f64 / sw) * 100.0).round() as i32,
                    ((cy as f64 / sh) * 100.0).round() as i32,
                ],
                focused: e.focused,
            };
            cur_nodes.insert(e.key.clone(), node);
        }

        let window_changed = !self.initialized
            || self.last_title != snap.title
            || self.last_process != snap.process_name;

        let mut added = Vec::new();
        let mut changed = Vec::new();
        let mut removed = Vec::new();
        let mut unchanged_count = 0usize;

        for (k, node) in &cur_nodes {
            match self.last_nodes.get(k) {
                None => added.push(node.clone()),
                Some(prev) if prev != node => changed.push(node.clone()),
                Some(_) => unchanged_count += 1,
            }
        }
        for k in self.last_nodes.keys() {
            if !cur_nodes.contains_key(k) {
                removed.push(k.clone());
            }
        }

        self.last_title = snap.title.clone();
        self.last_process = snap.process_name.clone();
        self.last_nodes = cur_nodes;
        self.initialized = true;

        SkeletonDelta {
            window_changed,
            added,
            removed,
            changed,
            unchanged_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SkeletonTracker;
    use crate::observe::{PixelRect, UiElement, WindowSnapshot};

    fn snap(title: &str, els: Vec<UiElement>) -> WindowSnapshot {
        WindowSnapshot {
            hwnd: 1,
            process_name: "brave.exe".into(),
            title: title.into(),
            screen_w: 1000,
            screen_h: 1000,
            elements: els,
            uia_ms: 10,
        }
    }

    fn el(key: &str, name: &str, val: &str, x: i32) -> UiElement {
        UiElement {
            key: key.into(),
            index: 1,
            role: "button".into(),
            name: name.into(),
            value: val.into(),
            focused: false,
            rect: PixelRect {
                left: x,
                top: 10,
                right: x + 20,
                bottom: 30,
            },
        }
    }

    #[test]
    fn test_skeleton_diff_detects_add_remove_change() {
        let mut tr = SkeletonTracker::new();
        let d1 = tr.diff_and_update(&snap("A", vec![el("k1", "OK", "", 100), el("k2", "X", "", 200)]));
        assert!(d1.window_changed);
        assert_eq!(d1.added.len(), 2);
        assert_eq!(d1.unchanged_count, 0);

        let d2 = tr.diff_and_update(&snap(
            "A",
            vec![el("k1", "OK", "novo", 100), el("k3", "Abrir", "", 300)],
        ));
        assert!(!d2.window_changed);
        assert_eq!(d2.added.len(), 1);
        assert_eq!(d2.added[0].key, "k3");
        assert_eq!(d2.removed, vec!["k2".to_string()]);
        assert_eq!(d2.changed.len(), 1);
        assert_eq!(d2.changed[0].key, "k1");
        assert_eq!(d2.unchanged_count, 0);

        let d3 = tr.diff_and_update(&snap(
            "A",
            vec![el("k1", "OK", "novo", 100), el("k3", "Abrir", "", 300)],
        ));
        assert!(d3.is_empty());
        assert_eq!(d3.unchanged_count, 2);
    }
}
