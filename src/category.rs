// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

/// How many sound categories the model has. One more than [`IgfxCategory::ALL`]: number 14 repeats
/// sounds of the others, so the list leaves it out.
pub const NUM_CATEGORIES: usize = 17;

/// The types of sound to choose from, by their number in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IgfxCategory {
    Synth = 0,
    Bass = 1,
    Pad = 2,
    Lead = 3,
    Keys = 4,
    Sfx = 5,
    Sequence = 6,
    Ambient = 7,
    Experimental = 8,
    Snare = 9,
    Kick = 10,
    Percussion = 11,
    Hat = 12,
    Cymbal = 13,
    Atonal = 15,
    Weird = 16,
}

impl IgfxCategory {
    /// All types, in the order of the model.
    pub const ALL: [Self; NUM_CATEGORIES - 1] = [
        Self::Synth,
        Self::Bass,
        Self::Pad,
        Self::Lead,
        Self::Keys,
        Self::Sfx,
        Self::Sequence,
        Self::Ambient,
        Self::Experimental,
        Self::Snare,
        Self::Kick,
        Self::Percussion,
        Self::Hat,
        Self::Cymbal,
        Self::Atonal,
        Self::Weird,
    ];

    /// The types in the columns of the **TYPE** list.
    pub const UI_GROUPS: [(&'static str, &'static [Self]); 3] = [
        (
            "MELODIC",
            &[
                Self::Synth,
                Self::Bass,
                Self::Pad,
                Self::Lead,
                Self::Keys,
                Self::Sequence,
            ],
        ),
        (
            "DRUMS",
            &[
                Self::Kick,
                Self::Snare,
                Self::Hat,
                Self::Cymbal,
                Self::Percussion,
            ],
        ),
        (
            "TEXTURE",
            &[
                Self::Ambient,
                Self::Sfx,
                Self::Atonal,
                Self::Weird,
                Self::Experimental,
            ],
        ),
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[must_use]
    pub fn from_index(idx: usize) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.index() == idx)
    }

    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Synth => "synth",
            Self::Bass => "bass",
            Self::Pad => "pad",
            Self::Lead => "lead",
            Self::Keys => "keys",
            Self::Sfx => "sfx",
            Self::Sequence => "sequence",
            Self::Ambient => "ambient",
            Self::Experimental => "experimental",
            Self::Snare => "snare",
            Self::Kick => "kick",
            Self::Percussion => "percussion",
            Self::Hat => "hat",
            Self::Cymbal => "cymbal",
            Self::Atonal => "atonal",
            Self::Weird => "weird",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Synth => "SYNTH",
            Self::Bass => "BASS",
            Self::Pad => "PAD",
            Self::Lead => "LEAD",
            Self::Keys => "KEYS",
            Self::Sfx => "SFX",
            Self::Sequence => "SEQUENCE",
            Self::Ambient => "AMBIENT",
            Self::Experimental => "EXPERIMENTAL",
            Self::Snare => "SNARE",
            Self::Kick => "KICK",
            Self::Percussion => "PERCUSSION",
            Self::Hat => "HAT",
            Self::Cymbal => "CYMBAL",
            Self::Atonal => "ATONAL",
            Self::Weird => "WEIRD",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_has_every_type_once() {
        let mut listed: Vec<_> = IgfxCategory::UI_GROUPS
            .iter()
            .flat_map(|(_, types)| types.iter().map(|t| t.index()))
            .collect();
        listed.sort_unstable();
        assert_eq!(listed, IgfxCategory::ALL.map(IgfxCategory::index));
    }
}
