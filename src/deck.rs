// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{IgfxCategory, IgfxRng, NUM_CATEGORIES};

/// The sounds of every category in random order, so that repeated clicks play all of them before one
/// comes back. [`IgfxModel::new_deck`](crate::IgfxModel::new_deck) makes one of the right size.
#[derive(Debug, Clone)]
pub struct IgfxDeck {
    piles: Vec<Pile>,
}

#[derive(Debug, Clone)]
struct Pile {
    order: Vec<usize>,
    cursor: usize,
    last: Option<usize>,
}

impl Pile {
    fn shuffle(&mut self, rng: &mut IgfxRng) {
        for (i, slot) in self.order.iter_mut().enumerate() {
            *slot = i;
        }
        for i in (1..self.order.len()).rev() {
            self.order.swap(i, rng.below(i + 1));
        }
        // The last one of the old order shouldn't come first now.
        if self.order.first().copied() == self.last {
            let end = self.order.len() - 1;
            self.order.swap(0, end);
        }
        self.cursor = 0;
    }
}

impl IgfxDeck {
    /// A deck for `slots` sounds a category.
    ///
    /// # Panics
    /// If `slots` is 0.
    #[must_use]
    pub fn new(slots: usize, rng: &mut IgfxRng) -> Self {
        assert!(slots > 0, "a category has at least one sound");
        let piles = (0..NUM_CATEGORIES)
            .map(|_| {
                let mut pile = Pile {
                    order: vec![0; slots],
                    cursor: 0,
                    last: None,
                };
                pile.shuffle(rng);
                pile
            })
            .collect();
        Self { piles }
    }

    /// The next sound of `category`.
    pub fn next_slot(&mut self, category: IgfxCategory, rng: &mut IgfxRng) -> usize {
        let pile = &mut self.piles[category.index()];
        if pile.cursor >= pile.order.len() {
            pile.shuffle(rng);
        }
        let slot = pile.order[pile.cursor];
        pile.cursor += 1;
        pile.last = Some(slot);
        slot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sound_plays_before_one_comes_back() {
        for slots in [2, 16, 128] {
            let mut rng = IgfxRng::new(0x1234_5678_9ABC_DEF0);
            let mut deck = IgfxDeck::new(slots, &mut rng);
            let mut before = usize::MAX;
            for _ in 0..3 {
                let mut seen = vec![false; slots];
                for _ in 0..slots {
                    let slot = deck.next_slot(IgfxCategory::Bass, &mut rng);
                    assert_ne!(slot, before, "twice in a row");
                    assert!(!seen[slot], "{slot} came back early");
                    seen[slot] = true;
                    before = slot;
                }
            }
        }
    }
}
