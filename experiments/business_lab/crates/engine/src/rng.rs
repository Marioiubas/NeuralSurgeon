//! Keyed random streams: value `n` of a stream is SHA-256(seed, name, n).
//!
//! Each consumer has its own stream, so adding one does not change what the others draw.

use sha2::{Digest, Sha256};

#[derive(Clone)]
pub struct Stream {
    prefix: Sha256,
    counter: u64,
}

impl Stream {
    pub fn new(seed: u64, name: &str) -> Self {
        let mut prefix = Sha256::new();
        prefix.update(b"bizlab-rng/1");
        prefix.update(seed.to_be_bytes());
        prefix.update((name.len() as u64).to_be_bytes());
        prefix.update(name.as_bytes());
        Self { prefix, counter: 0 }
    }

    fn next(&mut self) -> u64 {
        let mut hash = self.prefix.clone();
        hash.update(self.counter.to_be_bytes());
        self.counter += 1;
        let digest = hash.finalize();
        u64::from_be_bytes(digest[..8].try_into().expect("a digest has 32 bytes"))
    }

    /// Uniform in `0..n`, without modulo bias.
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "empty range");
        let limit = u64::MAX - u64::MAX % n;
        loop {
            let x = self.next();
            if x < limit {
                return x % n;
            }
        }
    }

    /// Uniform in `lo..=hi`.
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        assert!(lo <= hi, "empty range");
        lo + self.below((hi - lo) as u64 + 1) as i64
    }

    pub fn percent(&mut self, p: u64) -> bool {
        self.below(100) < p
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_repeat_and_do_not_depend_on_each_other() {
        let draw = |seed, name| {
            let mut s = Stream::new(seed, name);
            (0..5).map(|_| s.below(1_000_000)).collect::<Vec<_>>()
        };
        assert_eq!(draw(1, "a"), draw(1, "a"));
        assert_ne!(draw(1, "a"), draw(1, "b"));
        assert_ne!(draw(1, "a"), draw(2, "a"));
    }

    #[test]
    fn draws_cover_the_range_evenly() {
        let mut s = Stream::new(7, "even");
        let mut counts = [0; 6];
        for _ in 0..60_000 {
            counts[(s.range(1, 6) - 1) as usize] += 1;
        }
        assert!(counts.iter().all(|c| (9_500..10_500).contains(c)), "{counts:?}");
    }
}
