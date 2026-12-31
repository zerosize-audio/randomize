// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The randomizer's controls, two rows for a plugin's main page.
//!
//!   Row 1: `AMOUNT ──────────●  100%  [ RANDOM ]  [ UNDO ]`
//!   Row 2: `TYPE   [ SYNTH       ▾ ]    SCOPE   ALL  OPS  FILTER  FX`
//!
//! **TYPE** is a box as wide as the slider above it. A click lists all types in columns, and a click on
//! one of them makes a sound of that type. Alt-click or a right-click goes back to **SYNTH**.

use egui::{
    Align2, Area, Context, CornerRadius, CursorIcon, Id, Key, Modifiers, Order, Rect, Response,
    Sense, Stroke, StrokeKind, Ui, UiBuilder, pos2, vec2,
};
use zerosize_ui::{
    AmountSlider, Button, Icon, PopupList, Segment, Skin, Type, entry, metrics, paint_tracked,
    text, tracked_width,
};

use crate::value_entry;
use crate::{IgfxCategory, IgfxDeck, IgfxModel, IgfxRng};

/// Length of the **AMOUNT** slider and of the **TYPE** box under it.
const FIELD_W: f32 = 276.0;
/// Gap between the captions and the fields, as in [`AmountSlider`].
const CAPTION_GAP: f32 = 20.0;

/// Whether the list of types is open is kept under this.
fn types_id() -> Id {
    Id::unique("igfx-types")
}

/// Open or close the list of types.
pub fn set_types_open(ctx: &Context, open: bool) {
    PopupList::set_open(ctx, types_id(), open);
}

/// What the controls show and use. Keep it in the editor's state.
pub struct IgfxUiState {
    pub model: IgfxModel,
    pub category: IgfxCategory,
    pub amount: f32,
    pub scope: usize,
    pub rng: IgfxRng,
    pub deck: IgfxDeck,
}

impl IgfxUiState {
    /// The controls at **SYNTH** and full amount.
    #[must_use]
    pub fn new(model: IgfxModel) -> Self {
        let mut rng = IgfxRng::from_clock();
        let deck = model.new_deck(&mut rng);
        Self {
            model,
            category: IgfxCategory::Synth,
            amount: 1.0,
            scope: 0,
            rng,
            deck,
        }
    }
}

/// What was clicked in [`draw_igfx_controls`], for the plugin to do.
#[derive(Debug, Default, Clone, Copy)]
pub struct IgfxActions {
    pub generate: bool,
    pub undo: bool,
}

/// Draws **AMOUNT**, **RANDOM** and **UNDO**, and **TYPE** and **SCOPE** in a second row.
pub fn draw_igfx_controls(
    ui: &mut Ui,
    state: &mut IgfxUiState,
    scopes: &[&str],
    can_undo: bool,
) -> IgfxActions {
    let mut actions = IgfxActions::default();

    // Row 1: Wide AMOUNT slider + RANDOM button (no icon) + UNDO button
    let row = ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 14.0;

        // 1. AmountSlider (0..100% morph/blend from current patch toward IGFX target)
        let prev_pct = (state.amount * 100.0).round() as i32;
        let alt_held = ui.input(|i| i.modifiers.alt);
        let resp = ui.add(AmountSlider::new(&mut state.amount).track(FIELD_W));
        let pre = value_entry::before_press(ui, &resp, prev_pct);
        if alt_held && resp.clicked() {
            state.amount = 1.0;
        }
        let key = resp.id.with("igfx-amount-typed");
        if resp.double_clicked() && !alt_held {
            let restored = pre.unwrap_or(prev_pct);
            state.amount = (restored as f32 / 100.0).clamp(0.0, 1.0);
            entry::open(ui.ctx(), key, format!("{restored}%"));
        }
        let val_rect = Rect::from_min_size(
            pos2(resp.rect.right() - 10.0, resp.rect.center().y - 14.0),
            vec2(78.0, 28.0),
        );
        if let Some(pct) = entry::show(ui, key, val_rect, &|t| {
            value_entry::read_with_units(t, 0, 100, &|v| format!("{v}%"))
        }) {
            state.amount = (pct as f32 / 100.0).clamp(0.0, 1.0);
        }

        // 2. RANDOM Generate Button (clean text button, no icon)
        if ui
            .add(Button::new("RANDOM").strong(true).width(154.0))
            .clicked()
        {
            actions.generate = true;
        }

        // 3. UNDO Button (restores full pre-randomization patch state)
        if ui
            .add_enabled(can_undo, Button::new("UNDO").width(96.0))
            .clicked()
        {
            actions.undo = true;
        }
    });

    // Row 2: TYPE under the slider, and SCOPE up to the right edge of UNDO.
    let above = row.response.rect;
    let (row, _) = ui.allocate_exact_size(vec2(above.width(), metrics::BUTTON_H), Sense::hover());
    let y = row.center().y;
    let skin = Skin::current(ui.ctx());
    let painter = ui.painter().clone();
    let caption = |x: f32, text: &str| {
        let at = pos2(x, y);
        paint_tracked(
            &painter,
            at,
            Align2::LEFT_CENTER,
            text,
            Type::CAPTION,
            skin.ink_2(),
        );
    };
    let caption_w = tracked_width(&painter, Type::CAPTION, "AMOUNT");
    caption(row.left(), "TYPE");
    let field = Rect::from_min_size(
        pos2(row.left() + caption_w + CAPTION_GAP, row.top()),
        vec2(FIELD_W, metrics::BUTTON_H),
    );
    actions.generate |= type_field(ui, field, &mut state.category);

    if !scopes.is_empty() {
        let gap = metrics::SPACE_6;
        let options: f32 = scopes
            .iter()
            .map(|s| tracked_width(&painter, Type::SEGMENT, s) + gap)
            .sum::<f32>()
            - gap;
        let left = row.right() - options;
        caption(
            left - gap - tracked_width(&painter, Type::CAPTION, "SCOPE"),
            "SCOPE",
        );
        // The segment puts its text under its middle, for a row of large values. Here it stands beside
        // text that is centred.
        let up = text::center_for_baseline(text::row_baseline(y), Type::SEGMENT) - y;
        let place = Rect::from_min_size(
            pos2(left, y - text::row_baseline(0.0) - 8.0 - up),
            vec2(options, metrics::BUTTON_H),
        );
        ui.scope_builder(UiBuilder::new().max_rect(place), |ui| {
            ui.add(Segment::new(&mut state.scope, scopes).gap(gap));
        });
    }

    actions
}

/// The box with the chosen type, and its list. True when a type was picked from the list.
fn type_field(ui: &mut Ui, rect: Rect, category: &mut IgfxCategory) -> bool {
    let id = types_id();
    let field = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let reset = field.secondary_clicked() || field.clicked() && ui.input(|i| i.modifiers.alt);
    let mut open = PopupList::is_open(ui.ctx(), id);
    if reset {
        *category = IgfxCategory::Synth;
        open = false;
    } else if field.clicked() {
        open = !open;
    }

    paint_field(ui, rect, &field, open, *category);
    let mut picked = None;
    if open {
        let list = type_list(ui.ctx(), rect, *category);
        picked = list.picked;
        open = !list.close;
    }
    PopupList::set_open(ui.ctx(), id, open);
    if let Some(picked) = picked {
        *category = picked;
    }
    picked.is_some()
}

fn paint_field(ui: &Ui, rect: Rect, field: &Response, open: bool, category: IgfxCategory) {
    let skin = Skin::current(ui.ctx());
    let radius = CornerRadius::same(metrics::RADIUS_MD);
    let painter = ui.painter();
    if open || field.is_pointer_button_down_on() {
        painter.rect_filled(rect, radius, skin.press());
    }
    let border = if open || field.hovered() {
        skin.ink
    } else {
        skin.line_hi()
    };
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(1.0_f32, border),
        StrokeKind::Inside,
    );
    let y = rect.center().y;
    let left = pos2(rect.left() + metrics::SPACE_4, y);
    paint_tracked(
        painter,
        left,
        Align2::LEFT_CENTER,
        category.label(),
        Type::BUTTON,
        skin.accent,
    );
    let arrow = if open { Icon::Up } else { Icon::Down };
    arrow.paint(
        painter,
        pos2(rect.right() - metrics::SPACE_4 - Icon::SIZE / 2.0, y),
        skin.ink_2(),
    );
}

struct TypeList {
    picked: Option<IgfxCategory>,
    close: bool,
}

/// The types under their headings, in a panel below `anchor`.
fn type_list(ctx: &Context, anchor: Rect, current: IgfxCategory) -> TypeList {
    const PAD: f32 = 8.0; // with an item's own 8, its text starts under the text of the box
    const COLUMN_W: f32 = 152.0;
    const HEADING_H: f32 = 32.0;
    const ROW_H: f32 = 30.0;

    let columns = IgfxCategory::UI_GROUPS;
    let rows = columns
        .iter()
        .map(|(_, types)| types.len())
        .max()
        .unwrap_or(0);
    let panel = Rect::from_min_size(
        pos2(anchor.left(), anchor.bottom() + metrics::SPACE_2),
        vec2(
            COLUMN_W * columns.len() as f32 + 2.0 * PAD,
            HEADING_H + ROW_H * rows as f32 + 2.0 * PAD,
        ),
    );
    let skin = Skin::current(ctx);
    let id = types_id();
    let picked = Area::new(id.with("list"))
        .order(Order::Foreground)
        .fixed_pos(panel.min)
        .constrain(false)
        .movable(false)
        .fade_in(false)
        .show(ctx, |ui| {
            // The panel takes the clicks, so that none reach the page under it.
            let _ = ui.allocate_rect(panel, Sense::click());
            let painter = ui.painter();
            painter.rect(
                panel,
                CornerRadius::same(metrics::RADIUS_LG),
                skin.ground,
                Stroke::new(1.0_f32, skin.line_hi()),
                StrokeKind::Inside,
            );
            let mut picked = None;
            for (column, (heading, types)) in columns.iter().enumerate() {
                let top = panel.min + vec2(PAD + COLUMN_W * column as f32, PAD);
                paint_tracked(
                    painter,
                    top + vec2(metrics::SPACE_2, HEADING_H / 2.0 - metrics::SPACE_1),
                    Align2::LEFT_CENTER,
                    heading,
                    Type::SUBLABEL,
                    skin.ink_3(),
                );
                for (row, &category) in types.iter().enumerate() {
                    let cell = Rect::from_min_size(
                        top + vec2(0.0, HEADING_H + ROW_H * row as f32),
                        vec2(COLUMN_W, ROW_H),
                    );
                    let item = ui
                        .interact(cell, id.with(category), Sense::click())
                        .on_hover_cursor(CursorIcon::PointingHand);
                    let chosen = category == current;
                    if chosen || item.hovered() {
                        let fill = if chosen { skin.press() } else { skin.field() };
                        painter.rect_filled(cell, CornerRadius::same(metrics::RADIUS_MD), fill);
                    }
                    paint_tracked(
                        painter,
                        pos2(cell.left() + metrics::SPACE_2, cell.center().y),
                        Align2::LEFT_CENTER,
                        category.label(),
                        Type::BUTTON.sized(12.0),
                        if chosen { skin.accent } else { skin.ink },
                    );
                    if item.clicked() {
                        picked = Some(category);
                    }
                }
            }
            picked
        })
        .inner;
    let escape = ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
    let outside = ctx.input(|i| {
        i.pointer.any_click()
            && (i.pointer.interact_pos()).is_some_and(|p| !panel.contains(p) && !anchor.contains(p))
    });
    TypeList {
        picked,
        close: picked.is_some() || escape || outside,
    }
}
