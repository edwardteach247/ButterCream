use super::*;

const SIZE: (f32, f32) = (1920.0, 1080.0);

fn scene() -> Scene {
    let row = |label: &str, section: usize, keys: &[&str]| Bind {
        lines: vec![label.to_owned()],
        label: label.to_owned(),
        english: label.to_owned(),
        section: SECTIONS[section],
        axis: None,
        keys: keys.iter().map(|k| (*k).to_owned()).collect(),
        default: None,
    };
    let mut rows = vec![
        row("Pause", 0, &["P"]),
        row("First / Third person", 0, &["V"]),
        row(&i18n::text("bind-cinematic-camera"), 0, &["R"]),
        row("Character selector  (hold)", 0, &["Alt"]),
        row("Menu select", 0, &["Mouse1", "Enter"]),
        row("Radio tab left  (in radio menu)", 0, &["WheelUp"]),
        row("Special ability", 0, &[]),
        row("Sprint", 1, &["Shift"]),
        row("Crouch / Stealth", 1, &["Ctrl", "Backspace"]),
        row("Fire weapon", 2, &["Mouse1"]),
    ];
    rows.extend((0..60).map(|n| row(&format!("Action {n}"), 2 + n / 10, &["0x2D"])));
    let (mut values, mut chosen) = ([0.0; SETTINGS], [0; SETTINGS]);
    values[..5].copy_from_slice(&[USUAL, USUAL, 0.3, 70.0, 0.75]);
    for speed in SPEED {
        values[speed] = crate::steering::DEFAULT_SPEED;
    }
    chosen[INVERT] = 1;
    let (languages, language) = i18n::choices();
    Scene { binds: Arc::new(rows), values, chosen, languages, language, ..Scene::default() }
}

fn panel() -> Panel {
    Panel { open: true, scene: scene(), read: Some(Instant::now() + Duration::from_secs(3600)), ..Panel::default() }
}

/// An event at a place in the panel's own measures.
fn event(p: &Panel, act: Act, (x, y): (f32, f32)) -> Event {
    let g = geo(SIZE, p.scene.place, 0);
    Event { act, at: (g.x + x * g.k, g.y + y * g.k), size: SIZE }
}

fn mouse(p: &mut Panel, act: Act, at: (f32, f32)) {
    let e = event(p, act, at);
    p.mouse(e, Instant::now());
}

/// Key `n` of the binding whose row's middle is `row`.
fn slot_at(row: (f32, f32), n: usize) -> (f32, f32) {
    (slot_rect(0.0, n).0 + 20.0, row.1)
}

/// The middle of binding `i`'s row, left of its keys.
fn row_at(p: &Panel, i: usize) -> (f32, f32) {
    let y = p.scene.placed().into_iter().find(|(l, _)| *l == Line::Bind(i)).unwrap().1;
    (200.0, LIST.1 + y - p.scene.scroll + 19.0)
}

#[test]
fn every_line_is_under_the_mouse_where_it_is_painted() {
    let mut p = panel();
    for scroll in [0.0, 333.0, 1e6] {
        p.scene.scroll_to(scroll);
        for i in 0..p.scene.binds.len() {
            let at = row_at(&p, i);
            let shows = inside(LIST, at);
            assert_eq!(p.scene.spot(at) == Some(Spot::Bind(i)), shows, "{i} at {at:?}");
            if shows && at.1 + 12.0 < LIST.3 {
                // The second place is the + once there is a first key.
                let second = if p.scene.binds[i].keys.is_empty() { Spot::Bind(i) } else { Spot::Slot(i, 1) };
                assert_eq!(p.scene.spot(slot_at(at, 0)), Some(Spot::Slot(i, 0)));
                assert_eq!(p.scene.spot(slot_at(at, 1)), Some(second));
                assert_eq!(p.scene.spot((510.0, at.1)), Some(Spot::Default(i)));
                assert_eq!(p.scene.spot((543.0, at.1)), Some(Spot::Unbind(i)));
            }
        }
    }
    assert_eq!(p.scene.spot((-1.0, 300.0)), None);
}

#[test]
fn a_click_on_a_key_awaits_it_and_a_click_on_another_moves_there() {
    let mut p = panel();
    let (row, other) = (row_at(&p, 1), row_at(&p, 3));
    let (first, second) = (slot_at(row, 0), slot_at(other, 1));
    // The row itself is only picked.
    mouse(&mut p, Act::Press(LMB), row);
    assert_eq!((p.scene.waiting, p.scene.picked, p.scene.slot), (None, 1, None));
    mouse(&mut p, Act::Press(LMB), first);
    assert_eq!(p.scene.waiting, Some((1, 0)));
    // Not bound to the left button: the player changed their mind.
    mouse(&mut p, Act::Release(LMB), first);
    mouse(&mut p, Act::Press(LMB), second);
    assert_eq!(p.scene.waiting, Some((3, 1)));
    assert!(p.binds_here(second, (3, 1)) && p.binds_here(other, (3, 1)) && p.binds_here((-50.0, 10.0), (3, 1)));
    assert!(!p.binds_here(first, (3, 1)) && !p.binds_here(slot_at(other, 0), (3, 1)));
    // Elsewhere on the panel only ends the wait, and does what is there.
    mouse(&mut p, Act::Press(LMB), (tab_rect(1).0 + 5.0, 80.0));
    assert_eq!((p.scene.waiting, p.scene.tab), (None, 1));
}

#[test]
fn the_wheel_scrolls_and_the_bar_drags() {
    let mut p = panel();
    let at = row_at(&p, 2);
    mouse(&mut p, Act::Wheel(-120), at);
    assert_eq!(p.scene.scroll, 114.0);
    mouse(&mut p, Act::Wheel(1200), at);
    assert_eq!(p.scene.scroll, 0.0);
    let thumb = p.scene.thumb().unwrap();
    mouse(&mut p, Act::Press(LMB), (574.0, thumb.1 + 5.0));
    mouse(&mut p, Act::Move, (574.0, 2000.0));
    assert_eq!(p.scene.scroll, p.scene.furthest());
    mouse(&mut p, Act::Release(LMB), (574.0, 2000.0));
    mouse(&mut p, Act::Move, (574.0, 0.0));
    assert_eq!(p.scene.scroll, p.scene.furthest());
}

#[test]
fn the_title_drags_the_panel_and_keeps_it_on_the_screen() {
    let mut p = panel();
    let was = geo(SIZE, None, 0);
    let grab = event(&p, Act::Press(LMB), (100.0, 20.0));
    p.mouse(grab, Instant::now());
    p.mouse(Event { act: Act::Move, at: (grab.at.0 - 300.0, grab.at.1 + 40.0), size: SIZE }, Instant::now());
    let now = geo(SIZE, p.scene.place, 0);
    assert_eq!((now.x, now.y), (was.x - 300.0, was.y + 40.0));
    p.mouse(Event { act: Act::Move, at: (-5000.0, 9000.0), size: SIZE }, Instant::now());
    let now = geo(SIZE, p.scene.place, 0);
    assert_eq!((now.x, now.y), (0.0, 1080.0 - HEIGHT));
}

#[test]
fn the_panel_starts_in_the_middle_of_a_very_wide_screen() {
    let g = geo((5120.0, 1440.0), None, 0);
    let right = g.x + WIDE * g.k;
    assert!(right < 2560.0 + 1280.0 && right > 2560.0 + 1150.0, "{right}");
    for size in [(1280.0, 720.0), (800.0, 600.0), (1080.0, 1920.0), (640.0, 480.0)] {
        let g = geo(size, None, 0);
        assert!(g.x >= 0.0 && g.y >= 0.0 && g.x + WIDE * g.k <= size.0 + 1.0 && g.y + HEIGHT * g.k <= size.1 + 1.0, "{size:?}");
    }
}

#[test]
fn a_category_is_all_that_the_list_and_the_keyboard_show() {
    let mut p = panel();
    let chip = |i: usize| (chip_rect(i).0 + 5.0, chip_rect(i).1 + 5.0);
    let on = |p: &Panel, mark: &str| {
        let cap = keyboard::caps().iter().find(|c| c.mark == mark).unwrap();
        let uses = keyboard::uses(&p.scene);
        keyboard::on(cap, &uses).iter().map(|u| p.scene.binds[u.bind].label.clone()).collect::<Vec<_>>()
    };
    assert_eq!(on(&p, "LMB"), ["Menu select", "Fire weapon"]);
    p.scene.scroll_to(500.0);
    // Combat, after "All", "General" and "On foot".
    mouse(&mut p, Act::Press(LMB), chip(3));
    assert_eq!((p.scene.section, p.scene.scroll), (Some(2), 0.0));
    assert!(p.scene.lines().iter().all(|l| !matches!(l, Line::Bind(i) if p.scene.binds[*i].section != SECTIONS[2])));
    assert!(!p.scene.lines().contains(&Line::ResetAll), "it would reset what is not shown too");
    assert_eq!(on(&p, "LMB"), ["Fire weapon"]);
    assert!(on(&p, "Shift").is_empty());
    // The search looks everywhere.
    mouse(&mut p, Act::Press(LMB), (200.0, 130.0));
    p.typed(0, b"SPR", Instant::now());
    assert_eq!((p.scene.section, on(&p, "Shift")), (None, vec!["Sprint".to_owned()]));
    mouse(&mut p, Act::Press(LMB), chip(0));
    assert!(p.scene.section.is_none() && p.scene.search.is_empty());
    assert_eq!(on(&p, "LMB").len(), 2);
}

#[test]
fn the_mouse_is_on_every_key_drawn() {
    let mut p = panel();
    let caps = keyboard::caps();
    for (i, cap) in caps.iter().enumerate() {
        let r = cap.at;
        assert!(r.0 > WIDTH && r.2 < WIDE && r.1 > 98.0 && r.3 <= LIST.3, "{}", cap.mark);
        assert!(caps[..i].iter().all(|o| o.at.2 <= r.0 || r.2 <= o.at.0 || o.at.3 <= r.1 || r.3 <= o.at.1), "{} is on another", cap.mark);
        let at = ((r.0 + r.2) / 2.0, (r.1 + r.3) / 2.0);
        assert_eq!(p.scene.spot(at), Some(Spot::Cap(i)));
    }
    // It is the bindings' alone.
    let at = (caps[0].at.0 + 5.0, caps[0].at.1 + 5.0);
    p.turn_to(1);
    assert_eq!(p.scene.spot(at), None);
}

fn shipped() -> Vec<Bind> {
    binds::parse(include_str!("../../../../larp-native/src/native-bindings.example.ini"))
}

#[test]
fn every_default_key_is_on_the_keyboard() {
    let s = Scene { binds: Arc::new(shipped()), ..Scene::default() };
    let uses = keyboard::uses(&s);
    assert!(uses.len() > 80);
    for (i, row) in s.binds.iter().enumerate() {
        let found = keyboard::caps().iter().flat_map(|c| keyboard::on(c, &uses)).filter(|u| u.bind == i).count();
        assert!(found >= row.keys.len(), "{}: {:?}", row.label, row.keys);
    }
}

#[test]
fn the_search_takes_names_and_keys() {
    let s = scene();
    let found = |search: &str| s.binds.iter().filter(|b| search::matches(b, search)).map(|b| b.label.as_str()).collect::<Vec<_>>();
    assert_eq!(found("spr"), ["Sprint"]);
    assert_eq!(found("rint"), [""; 0]);
    assert_eq!(found("third person"), ["First / Third person"]);
    assert_eq!(found("lmb"), ["Menu select", "Fire weapon"]);
    assert_eq!(found("v"), ["First / Third person", "Action 10", "Action 11", "Action 12", "Action 13", "Action 14", "Action 15", "Action 16", "Action 17", "Action 18", "Action 19"]);
}

#[test]
fn the_search_takes_keys_only_once_it_is_clicked() {
    let mut p = panel();
    let now = Instant::now();
    p.step(0, b"S", &[], now);
    p.step(0, &[], &[], now);
    assert_eq!((p.scene.search.as_str(), p.scene.typing), ("", false));
    mouse(&mut p, Act::Press(LMB), (200.0, 130.0));
    p.step(0, b"S", &[], now);
    assert_eq!((p.scene.search.as_str(), p.scene.typing), ("s", true));
    // A click elsewhere leaves what it found, and takes the keyboard away.
    mouse(&mut p, Act::Press(LMB), (200.0, 600.0));
    p.step(0, b"SP", &[], now);
    assert_eq!((p.scene.search.as_str(), p.scene.typing), ("s", false));
    // Enter goes to the list, and does not await a key yet.
    mouse(&mut p, Act::Press(LMB), (200.0, 130.0));
    p.typed(CONFIRM, &[0x0D], now);
    assert!(!p.scene.typing && p.scene.waiting.is_none());
    // Escape leaves an empty search too, before it closes.
    mouse(&mut p, Act::Press(LMB), (562.0, 130.0));
    assert!(p.scene.search.is_empty());
    mouse(&mut p, Act::Press(LMB), (200.0, 130.0));
    p.typed(BACK, &[ESCAPE], now);
    assert!(p.open && !p.scene.typing);
}

#[test]
fn a_key_is_taken_off_only_after_a_yes() {
    let mut p = panel();
    let now = Instant::now();
    let key = slot_at(row_at(&p, 8), 1);
    let asked = |p: &Panel| p.scene.removal.as_ref().map(|r| (r.at, r.key, r.yes));
    mouse(&mut p, Act::Press(RMB), key);
    assert_eq!(asked(&p), Some((8, Some(1), true)));
    // The rest of the panel waits for the answer.
    mouse(&mut p, Act::Press(LMB), key);
    mouse(&mut p, Act::Press(RMB), key);
    mouse(&mut p, Act::Wheel(-120), key);
    assert_eq!((asked(&p), p.scene.waiting, p.scene.scroll), (Some((8, Some(1), true)), None, 0.0));
    p.typed(RIGHT, &[], now);
    assert_eq!(asked(&p), Some((8, Some(1), false)));
    p.typed(CONFIRM, &[], now);
    assert!(asked(&p).is_none());
    // Escape is a no, and leaves the panel open.
    mouse(&mut p, Act::Press(LMB), (543.0, key.1));
    assert_eq!(asked(&p), Some((8, None, true)));
    p.typed(BACK, &[ESCAPE], now);
    assert!(p.open && asked(&p).is_none());
    // No key there, nothing to ask.
    let (plus, unbind) = (slot_at(row_at(&p, 7), 1), (543.0, row_at(&p, 6).1));
    mouse(&mut p, Act::Press(RMB), plus);
    mouse(&mut p, Act::Press(LMB), unbind);
    assert!(asked(&p).is_none());
}

#[test]
fn typing_searches_and_escape_clears_it_before_it_closes() {
    let mut p = panel();
    let now = Instant::now();
    p.scene.typing = true;
    // Held since before: not typed.
    p.keys = vec![b'W'];
    assert!(p.step(0, b"W", &[], now));
    p.step(0, b"WS", &[], now);
    p.step(0, b"WSP", &[], now);
    assert_eq!(p.scene.search, "sp");
    assert_eq!(p.scene.pickable(), [6, 7]);
    p.step(0, &[BACKSPACE], &[], now);
    assert_eq!(p.scene.search, "s");
    p.step(BACK, &[ESCAPE], &[], now);
    assert!(p.open && p.scene.search.is_empty());
    p.step(0, &[], &[], now);
    p.step(BACK, &[ESCAPE], &[], now);
    assert!(!p.open);
    // The title does not get the Escape that closed it.
    assert!(p.step(BACK, &[ESCAPE], &[], now));
    assert!(!p.step(0, &[], &[], now));
}

#[test]
fn the_arrows_go_through_every_line_and_show_it() {
    let mut p = panel();
    let count = p.scene.pickable().len();
    for _ in 0..count {
        p.typed(DOWN, &[], Instant::now());
        let Some((line, y)) = p.scene.placed().into_iter().find(|(l, _)| match l {
            Line::Bind(i) => *i == p.scene.picked,
            Line::ResetAll => p.scene.picked == p.scene.binds.len(),
            Line::Head(_) => false,
        }) else {
            panic!("nothing picked")
        };
        assert!(y >= p.scene.scroll && y + line.height() <= p.scene.scroll + LIST.3 - LIST.1);
    }
    assert_eq!(p.scene.picked, 0);
    p.typed(UP, &[], Instant::now());
    assert_eq!(p.scene.picked, p.scene.binds.len());
}

/// The language is on the menu's own tab and on the phone's page: the arrows come to it, and the mouse finds it.
#[test]
fn the_language_is_on_its_tab_and_on_the_phones_page() {
    for tab in 1..=PHONE_PAGE {
        for act in [UP, DOWN] {
            let mut p = panel();
            p.scene.tab = tab;
            p.scene.setting = settings_of(tab).next().unwrap();
            let mut seen: Vec<usize> = Vec::new();
            for _ in settings_of(tab) {
                p.typed(act, &[], Instant::now());
                seen.push(p.scene.setting);
            }
            seen.sort_unstable();
            assert_eq!(seen, settings_of(tab).collect::<Vec<_>>());
        }
        let mut p = panel();
        p.scene.tab = tab;
        p.scene.scroll_to(0.0);
        let [back, on] = language_arrows(tab);
        let mid = (back.1 + back.3) / 2.0 - p.scene.scroll;
        let there = [back.0 + 5.0, back.2 + 5.0, on.0 + 5.0, on.2 + 5.0].map(|x| p.scene.spot((x, mid)));
        if tab == MENU_TAB || tab == PHONE_PAGE {
            assert_eq!(there, [Spot::Language(true), Spot::Language(false), Spot::Language(false), Spot::Setting(LANG)].map(Some));
        } else {
            assert!(!there.iter().any(|s| matches!(s, Some(Spot::Language(_)))));
        }
    }
}

#[test]
fn left_and_right_pick_one_of_a_rows_keys() {
    let mut p = panel();
    let now = Instant::now();
    p.scene.picked = 7;
    p.typed(RIGHT, &[], now);
    assert_eq!(p.scene.slot, Some(1));
    p.typed(RIGHT, &[], now);
    assert_eq!(p.scene.slot, Some(1));
    // Up to a row with no key: its + is the first place.
    p.typed(UP, &[], now);
    p.typed(CONFIRM, &[], now);
    assert_eq!(p.scene.waiting, Some((6, 0)));
}

#[test]
fn the_close_button_waits_for_the_release() {
    let mut p = panel();
    let at = (WIDE - 34.0, 30.0);
    mouse(&mut p, Act::Press(LMB), at);
    assert!(p.open);
    mouse(&mut p, Act::Release(LMB), (300.0, 300.0));
    assert!(p.open);
    mouse(&mut p, Act::Press(LMB), at);
    mouse(&mut p, Act::Release(LMB), at);
    assert!(!p.open);
}

#[test]
fn escape_and_a_pads_b_end_a_wait_without_closing() {
    let mut p = panel();
    let now = Instant::now();
    for (held, keys) in [(BACK, &[ESCAPE][..]), (PAD_BACK << 2, &[][..])] {
        p.wait_for(1, 0, now);
        p.step(held, keys, &[], now);
        assert!(p.open && p.scene.waiting.is_none());
        p.step(held, keys, &[], now);
        assert!(p.open, "the same press does not close it too");
        p.step(0, &[], &[], now);
    }
    p.wait_for(1, 0, now);
    p.step(0, &[], &[], now + WAIT_FOR_KEY + Duration::from_secs(1));
    assert!(p.scene.waiting.is_none());
}

#[test]
fn every_setting_has_a_row_that_can_be_shown() {
    for tab in [1, 2] {
        let all: Vec<usize> = settings_of(tab).collect();
        let mut seen = vec![all[0]];
        for _ in 1..all.len() {
            seen.push(setting_from(tab, *seen.last().unwrap(), 1));
        }
        assert!(all.iter().all(|s| seen.contains(s)) && setting_from(tab, all[0], all.len() - 1) == *seen.last().unwrap());
        assert!(seen.windows(2).all(|w| setting_top(w[0]) < setting_top(w[1])));
        // The arrows, down round to the first and up again: the one picked always shows whole.
        let mut p = panel();
        p.turn_to(tab);
        for key in [DOWN, UP] {
            for _ in 0..=all.len() {
                p.typed(key, &[], Instant::now());
                let top = setting_top(p.scene.setting) - p.scene.scroll;
                assert!(top >= SETTINGS_TOP && top + ROW_OF_SETTING <= SETTINGS_END + 0.01, "{} at {top}", p.scene.setting);
            }
        }
        for (page, s) in [(PAGE_DOWN, *seen.last().unwrap()), (PAGE_UP, all[0])] {
            // Enough pages for the longest tab.
            for _ in 0..4 {
                p.typed(0, &[page], Instant::now());
            }
            assert_eq!(p.scene.setting, s);
        }
        assert_eq!(p.scene.scroll, 0.0);
    }
}

#[test]
fn the_steering_tab_scrolls_and_the_mouse_finds_what_shows() {
    let mut p = panel();
    p.scene.scroll_to(200.0);
    p.turn_to(2);
    assert_eq!(p.scene.scroll, 0.0);
    mouse(&mut p, Act::Wheel(-1200), (300.0, 400.0));
    let end = p.scene.furthest();
    assert!(end > 0.0 && p.scene.scroll == end);
    for (s, i) in (0..VEHICLES).flat_map(|n| [WHEN[n], LEAN[n], FLIP[n], BEHIND[n]]).filter(|&s| s < SETTINGS).flat_map(|s| [(s, 0), (s, 1)]) {
        let r = choice_rect(s, i, 2);
        let at = (r.0 + 5.0, r.1 + 5.0 - end);
        assert_eq!(p.scene.spot(at) == Some(Spot::Choice(s, i)), at.1 >= SETTINGS_TOP, "{s} at {at:?}");
    }
    assert_eq!(p.scene.spot((300.0, SETTINGS_END + 5.0)), Some(Spot::Blank), "the footer");
    // The bar, back to the top.
    let thumb = p.scene.thumb().unwrap();
    mouse(&mut p, Act::Press(LMB), (thumb.0 + 4.0, thumb.1 + 5.0));
    mouse(&mut p, Act::Move, (thumb.0 + 4.0, -500.0));
    mouse(&mut p, Act::Release(LMB), (thumb.0 + 4.0, -500.0));
    assert_eq!(p.scene.scroll, 0.0);
    // The keys' list is where it was; the mouse's settings, with their headings, scroll from the top.
    p.turn_to(1);
    assert_eq!(p.scene.scroll, 0.0);
    p.turn_to(0);
    assert_eq!(p.scene.scroll, 200.0);
}

#[test]
fn the_slider_has_the_usual_value_and_both_ends() {
    for i in [MOUSE, SCOPE] {
        assert!((slider_value(i, slider_at(i, USUAL)) - USUAL).abs() < 1e-6);
        assert_eq!((slider_value(i, -1.0), slider_value(i, 2.0)), (SLOWEST, FASTEST));
        assert_ne!(slider_value(i, slider_at(i, SLOWEST) + 0.02), SLOWEST);
    }
    assert_eq!(slider_value(STEADY, slider_at(STEADY, 0.3)), 0.3);
    assert_eq!((slider_value(STEADY, -1.0), slider_value(STEADY, 2.0)), (STEADIEST, 1.0));
    assert_eq!(slider_value(PHONE, slider_at(PHONE, 70.0)), 70.0);
    assert_eq!(slider_value(OPACITY, slider_at(OPACITY, 0.6)), 0.6);
    assert_eq!((slider_value(OPACITY, -1.0), slider_value(OPACITY, 2.0)), (FAINTEST, 1.0));
    assert_eq!((slider_value(PHONE, -1.0), slider_value(PHONE, 2.0)), (SHORTEST, LONGEST));
    // An arrow's step moves it from anywhere.
    for n in 10..100 {
        let value = n as f32 / 100.0;
        assert!(slider_value(STEADY, slider_at(STEADY, value) + 0.02) > value, "{value}");
    }
}

#[test]
fn the_place_is_kept_beside_the_other_options() {
    let text = "# mine\nMenuKey = F2\n";
    let with_place = |text: &str, [x, y]: [f32; 2]| with_option(text, PLACE, &format!("{x}, {y}"), "Where");
    let first = with_place(text, [0.25, 1.0]);
    assert!(first.starts_with(text));
    assert_eq!(read_place(&first), Some([0.25, 1.0]));
    let second = with_place(&first, [0.5, 0.0]);
    assert_eq!(second.lines().count(), first.lines().count());
    assert_eq!(read_place(&second), Some([0.5, 0.0]));
    assert_eq!(read_place("MenuPlace = 3, 0"), None);
    assert_eq!(read_place(text), None);
    let french = with_option("# Language = de\nLanguage = auto\nLog = 1\n", LANGUAGE, "fr", "");
    assert_eq!(french, "# Language = de\nLanguage = fr\nLog = 1\n");
}

/// With the phone by touch alone: its settings and nothing else, however it is scrolled.
#[test]
fn the_phones_page_has_the_phones_settings() {
    assert_eq!(settings_of(PHONE_PAGE).collect::<Vec<_>>(), [PHONE, OPACITY, DOT, LANG]);
    let mut p = panel();
    p.scene.tab = PHONE_PAGE;
    p.scene.scroll_to(0.0);
    let scroll = p.scene.scroll;
    p.scene.scroll_to(9999.0);
    assert_eq!((p.scene.scroll, p.scene.thumb()), (scroll, None));
    let (_, high) = room(PHONE_PAGE);
    let mut seen = Vec::new();
    for y in 0..high as i32 {
        for x in (0..WIDTH as i32).step_by(4) {
            match p.scene.spot((x as f32, y as f32)).unwrap() {
                Spot::Setting(s) | Spot::Slider(s) | Spot::SliderReset(s) | Spot::Choice(s, _) if !seen.contains(&s) => seen.push(s),
                Spot::Setting(_) | Spot::Slider(_) | Spot::SliderReset(_) | Spot::Choice(..) | Spot::Language(_) | Spot::Title | Spot::Close | Spot::Blank => {}
                other => panic!("{other:?} at {x}, {y}"),
            }
        }
    }
    assert_eq!(seen, [PHONE, DOT, OPACITY, LANG], "from the top, each whole");
    assert_eq!(p.scene.spot((300.0, high + 1.0)), None);
    for s in settings_of(PHONE_PAGE) {
        let top = top_on(PHONE_PAGE, s) - scroll;
        assert!(top >= settings_top(PHONE_PAGE) && top + ROW_OF_SETTING <= settings_end(PHONE_PAGE) + 0.01);
    }
    let g = geo(SIZE, None, PHONE_PAGE);
    assert!(g.x + WIDTH * g.k <= SIZE.0 && g.x > SIZE.0 / 2.0);
}

/// Where it is drawn on a 32:9 screen, its title is what the mouse takes it by, to any corner.
#[test]
fn the_phones_page_is_dragged_by_its_title() {
    const WIDE_SCREEN: (f32, f32) = (7680.0, 2160.0);
    let mut p = panel();
    p.scene.tab = PHONE_PAGE;
    p.scene.scroll_to(0.0);
    let mut turn = |act, at| {
        p.mouse(Event { act, at, size: WIDE_SCREEN }, Instant::now());
        geo(WIDE_SCREEN, p.scene.place, PHONE_PAGE)
    };
    let g = turn(Act::Move, (0.0, 0.0));
    let grip = (100.0 * g.k, 20.0 * g.k);
    turn(Act::Press(LMB), (g.x + grip.0, g.y + grip.1));
    let (_, high) = room(PHONE_PAGE);
    for to in [(0.0, 0.0), (7680.0 - WIDTH * g.k, 2160.0 - high * g.k), (1000.0, 300.0)] {
        let now = turn(Act::Move, (to.0 + grip.0, to.1 + grip.1));
        assert!((now.x - to.0).abs() <= 1.0 && (now.y - to.1).abs() <= 1.0, "{to:?}: {}, {}", now.x, now.y);
    }
}

/// The panel with everything it may show, in the language of this thread.
fn scenes() -> Vec<(&'static str, Scene)> {
    let mut scenes = vec![("keys", scene()), ("waiting", scene()), ("search", scene()), ("mouse", scene()), ("end", scene()), ("remove", scene())];
    let default = |s: &mut Scene, i: usize, keys: &[&str]| Arc::make_mut(&mut s.binds)[i].default = Some(keys.iter().map(|k| (*k).to_owned()).collect());
    for (i, keys) in [(1, &["C"][..]), (4, &["Mouse1"]), (6, &["X"]), (7, &["Shift", "Z"]), (8, &["Ctrl", "Backspace"])] {
        for s in [0, 1, 5] {
            default(&mut scenes[s].1, i, keys);
        }
    }
    scenes[5].1.removal = Some(Removal { at: 8, row: scenes[5].1.binds[8].clone(), key: Some(0), yes: true });
    scenes[0].1.picked = 4;
    scenes[0].1.under = Some(Spot::Slot(4, 1));
    scenes[0].1.slot = Some(1);
    scenes[1].1.picked = 2;
    scenes[1].1.waiting = Some((2, 1));
    scenes[1].1.scroll = 20.0;
    scenes[2].1.search = "lmb".to_owned();
    scenes[2].1.typing = true;
    scenes[2].1.note = Some(Note { text: "Fire weapon: LMB.".to_owned(), also: Some("Also used by: Menu select, Fire drive-by weapon, Attack and 4 more".to_owned()) });
    scenes[2].1.picked = 9;
    scenes[3].1.tab = 1;
    scenes[4].1.scroll = scenes[4].1.furthest();
    scenes[4].1.asking = true;
    let cap = |mark: &str| keyboard::caps().iter().position(|c| c.mark == mark).map(Spot::Cap);
    let full = Scene { binds: Arc::new(shipped()), picked: usize::MAX, ..scene() };
    let steering = Scene { tab: 2, setting: STEER, ..scene() };
    let mut phone = Scene { tab: PHONE_PAGE, setting: PHONE, under: Some(Spot::Setting(PHONE)), ..scene() };
    phone.scroll_to(0.0);
    scenes.push(("phone", phone));
    scenes.push(("steering", steering.clone()));
    scenes.push(("steering-end", Scene { setting: BEHIND[4], scroll: steering.furthest(), ..steering }));
    scenes.push(("shipped-e", Scene { under: cap("E"), ..full.clone() }));
    scenes.push(("shipped-lmb", Scene { under: cap("LMB"), ..full.clone() }));
    scenes.push(("shipped-combat", Scene { under: cap("R"), section: Some(2), ..full.clone() }));
    scenes.push(("shipped-aircraft", Scene { under: cap("F5"), section: Some(5), ..full.clone() }));
    // Every row, a screen at a time.
    for (n, name) in ["shipped-0", "shipped-1", "shipped-2", "shipped-3", "shipped-4", "shipped-5", "shipped-6", "shipped-7", "shipped-8", "shipped-9"].into_iter().enumerate() {
        let mut s = full.clone();
        s.scroll_to(460.0 * n as f32);
        scenes.push((name, s));
    }
    // What the help says of what the mouse is on, and of a key with nothing on it.
    scenes.push(("on-default", Scene { under: Some(Spot::Default(3)), picked: 3, ..full.clone() }));
    scenes.push(("on-unbind", Scene { under: Some(Spot::Unbind(3)), picked: 3, ..full.clone() }));
    scenes.push(("on-changed", Scene { under: Some(Spot::Bind(1)), ..scenes[0].1.clone() }));
    scenes.push(("no-key-there", Scene { under: cap("F5"), ..full.clone() }));
    scenes.push(("no-key-in-category", Scene { under: cap("F5"), section: Some(1), ..full.clone() }));
    scenes.push(("esc", Scene { under: cap("Esc"), ..full.clone() }));
    scenes.push(("not-found", Scene { search: "xyz".to_owned(), under: cap("F5"), ..full.clone() }));
    scenes.push(("typing", Scene { typing: true, ..full.clone() }));
    scenes.push(("no-file", Scene { binds: Arc::default(), ..full }));
    // The settings from their top and down to their end; LAB with each thing its keyboard may say.
    for (n, name) in ["steering-0", "steering-1", "steering-2", "steering-3", "steering-4"].into_iter().enumerate() {
        let mut s = Scene { tab: 2, setting: STEER, ..scene() };
        s.scroll_to(420.0 * n as f32);
        scenes.push((name, s));
    }
    let mut mouse = Scene { tab: 1, ..scene() };
    mouse.scroll_to(1e6);
    scenes.push(("mouse-end", mouse));
    scenes.push(("settings", Scene { tab: MENU_TAB, setting: LANG, ..scene() }));
    scenes.push(("lab-off", Scene { tab: LAB_TAB, setting: ANALOG, ..scene() }));
    for (state, name) in ["lab-0", "lab-1", "lab-2", "lab-3"].into_iter().enumerate() {
        let mut s = Scene { tab: LAB_TAB, setting: ANALOG, lab_state: state as u32, ..scene() };
        s.chosen[ANALOG] = 1;
        scenes.push((name, s));
    }
    let changes = |n: usize, under| Scene { under, ..changes_panel(n).scene };
    scenes.push(("changes", changes(4, None)));
    scenes.push(("changes-one", changes(1, Some(Spot::Apply))));
    let warned = |n: usize, under| {
        let mut p = panel();
        p.open_warning(gamesettings::sample().into_iter().cycle().skip(if n == 1 { 1 } else { 0 }).take(n).collect());
        Scene { under, ..p.scene }
    };
    scenes.push(("warning", warned(3, None)));
    scenes.push(("warning-game", warned(2, Some(Spot::Later))));
    scenes.push(("warning-one", warned(1, None)));
    scenes.push(("warning-many", warned(12, None)));
    scenes
}

/// The mouse's pictures on every colour of key cap, after modifiers, and too many to fit.
fn mouse_pictures() -> Scene {
    let mut mice = Scene { picked: 1, slot: Some(0), ..scene() };
    let caps: [&[&str]; 9] = [&["Mouse1", "Mouse2"], &["WheelUp", "Mouse4"], &["Mouse5", "WheelDown"], &["Shift+Mouse1", "Ctrl+Mouse4"], &["Mouse3", "Mouse1", "Mouse2"], &["Mouse5", "Ctrl+Alt+WheelUp"], &["Mouse4", "Mouse1", "Mouse2", "Mouse3", "WheelUp"], &["Mouse4", "Mouse5"], &["Backspace", "Ctrl+Shift+Backspace"]];
    for (bind, keys) in Arc::make_mut(&mut mice.binds).iter_mut().zip(caps) {
        bind.keys = keys.iter().map(|k| (*k).to_owned()).collect();
        bind.default = Some(bind.keys.clone());
    }
    for changed in [2, 7] {
        Arc::make_mut(&mut mice.binds)[changed].default = Some(vec!["X".to_owned()]);
    }
    mice
}

/// Pictures of the panel over a stand-in for the game, in the folder `PANEL_PICTURES` names.
#[test]
fn it_paints_at_every_size() {
    let mut scenes = scenes();
    scenes.push(("mouse-pictures", mouse_pictures()));
    // Each size on a thread of its own: it is a lot of painting.
    std::thread::scope(|threads| {
        for k in [0.5, 1.0, 4.0 / 3.0] {
            for part in scenes.chunks(scenes.len().div_ceil(4)) {
                threads.spawn(move || paint_all(part, k));
            }
        }
    });
}

/// What the menu says after a change, with the longest names of rows, and each default an update changed.
fn long_scenes() -> Vec<(&'static str, Scene)> {
    let mut rows: Vec<String> = shipped().iter().map(|b| b.label.clone()).collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.chars().count()));
    let row = rows[0].as_str();
    let says = |text: String| Scene { note: Some(text.into()), tab: 1, ..scene() };
    let key = binds::key_text("Backspace");
    let mut all: Vec<(&'static str, Scene)> = [
        ("note-bound", tr!("note-bound", action = row, key = key.as_str())),
        ("note-no-key-there", tr!("note-no-key-there", action = row)),
        ("note-no-key-to-remove", tr!("note-no-key-to-remove", action = row)),
        ("note-dropped", tr!("note-dropped", action = row, key = key.as_str())),
        ("note-needs-key", tr!("note-needs-key", action = row)),
        ("note-only", tr!("note-only", action = row, key = key.as_str())),
        ("note-unbound", tr!("note-unbound", action = row)),
        ("note-to-default", tr!("note-to-default", action = row)),
        ("note-already-default", tr!("note-already-default", action = row)),
        ("help-default", tr!("help-default", action = row, keys = i18n::list(&[key.clone(), key.clone()]))),
        ("note-all-to-default", tr!("note-all-to-default")),
        ("note-all-already-default", tr!("note-all-already-default")),
        ("note-file-changed", tr!("note-file-changed")),
        ("changes-all-taken", tr!("changes-all-taken")),
        ("changes-none-taken", tr!("changes-none-taken")),
        ("changes-some-taken", tr!("changes-some-taken", taken = 12, count = 24)),
        ("changes-native-off", tr!("changes-native-off")),
        ("note-scope-follows", tr!("note-scope-follows")),
    ]
    .into_iter()
    .map(|(name, text)| (name, says(text)))
    .collect();
    let others = i18n::list(&["bind-horn", "bind-cover", "bind-attack"].map(i18n::text));
    let also = tr!("note-also-more", others = others.as_str(), count = 4);
    all.push(("note-also", Scene { note: Some(Note { text: tr!("note-bound", action = i18n::text("bind-fire"), key = "LMB"), also: Some(also) }), ..scene() }));
    all.push(("changes-not-saved", {
        let note = tr!("changes-not-saved", error = "Access is denied. (os error 5)");
        Scene { note: Some(note.into()), ..changes_panel(2).scene }
    }));
    let changes: Vec<&str> = i18n::ids().filter(|id| id.starts_with("change-") && !id.ends_with("-why")).collect();
    assert!(changes.len() >= 3);
    for id in changes {
        let mut s = changes_panel(2).scene;
        for card in &mut s.cards {
            card.change.title = i18n::text(id);
            card.change.why = i18n::text(&format!("{id}-why"));
            card.also = Some(tr!("changes-also", key = "Q", others = others.as_str()));
            for row in &mut card.rows {
                row.label = i18n::text("bind-vehicle-settings");
            }
        }
        all.push((id, s));
    }
    all
}

/// Every line of the menu in every language has room: nothing painted in all of its scenes is cut or runs over its
/// place. `PANEL_LANGUAGES` keeps it to some of them ("de it"), to run the others beside it.
#[test]
fn every_language_fits() {
    if !paint::has_its_fonts() {
        return eprintln!("skipped: the menu's font is not on this computer");
    }
    let only = std::env::var("PANEL_LANGUAGES").ok();
    let tags: Vec<&str> = i18n::languages().filter(|t| only.as_ref().is_none_or(|o| o.split(' ').any(|o| o == *t))).collect();
    let all = |tag| {
        i18n::speak(tag);
        scenes().into_iter().chain(long_scenes()).collect::<Vec<_>>()
    };
    // Every scene of every language, to whoever is free.
    let work: Vec<(&str, usize)> = tags.iter().flat_map(|&tag| (0..all(tag).len()).map(move |n| (tag, n))).collect();
    let (next, threads) = (std::sync::atomic::AtomicUsize::new(0), if only.is_some() { 3 } else { 8 });
    let mut cuts = std::collections::BTreeMap::new();
    std::thread::scope(|scope| {
        let paint = || {
            let (mut found, mut spoken, mut scenes) = (Vec::new(), "", Vec::new());
            while let Some(&(tag, n)) = work.get(next.fetch_add(1, Relaxed)) {
                if spoken != tag {
                    (spoken, scenes) = (tag, all(tag));
                }
                let (name, scene) = &scenes[n];
                for k in [1.0, 4.0 / 3.0] {
                    let picture = paint::paint(scene, k).unwrap();
                    found.extend(paint::cuts::take().into_iter().map(|(at, text)| ((tag, *name, at), text)));
                    if k == 1.0 {
                        save_picture(&format!("{tag}-{name}"), k, &picture);
                    }
                }
            }
            found
        };
        let all: Vec<_> = (0..threads).map(|_| scope.spawn(paint)).collect();
        cuts.extend(all.into_iter().flat_map(|t| t.join().unwrap()));
    });
    let english: std::collections::BTreeSet<_> = cuts.iter().filter(|((tag, ..), _)| *tag == "en").map(|(_, text)| text).collect();
    println!("cut in English: {english:#?}");
    // More settings than have room are counted instead: that scene is for it.
    let mut wrong: Vec<String> =
        cuts.iter().filter(|((tag, scene, _), _)| *tag != "en" && *scene != "warning-many").map(|((tag, scene, _), text)| format!("{tag}: {text}  ({scene})")).collect();
    wrong.sort_by(|a, b| a.split("  (").next().cmp(&b.split("  (").next()));
    wrong.dedup_by(|a, b| a.split("  (").next() == b.split("  (").next());
    assert!(wrong.is_empty(), "too long for its place:\n{}", wrong.join("\n"));
}

/// Fonts for scripts without spaces, or with many letters: lines end where they may, letters stand in the middle.
#[test]
fn lines_end_where_the_script_lets_them() {
    let lines = |text: &str| paint::pieces(text).into_iter().map(|(p, space)| if space { format!(" {p}") } else { p.to_owned() }).collect::<Vec<_>>();
    assert_eq!(lines("Two  words"), [" Two", " words"]);
    assert_eq!(lines("Num\u{A0}4 : non\u{A0}!"), [" Num\u{A0}4", " :", " non\u{A0}!"]);
    assert_eq!(lines("按 F2 键（默认）。"), [" 按", " F2", " 键", "（默", "认）。"]);
    assert_eq!(lines("ホイール"), [" ホ", "イー", "ル"]);
    assert_eq!(lines("무기 선택"), [" 무기", " 선택"]);
}

fn paint_all(scenes: &[(&str, Scene)], k: f32) {
    for (name, scene) in scenes {
        {
            let started = Instant::now();
            let picture = paint::paint(scene, k).unwrap();
            assert_eq!(picture.pixels.len(), (picture.width * picture.height) as usize);
            assert!(picture.pixels.iter().all(|p| p[0].max(p[1]).max(p[2]) <= p[3]), "colours times alpha");
            save_picture(name, k, &picture);
            if std::env::var_os("PANEL_PICTURES").is_some() {
                println!("{name} x{k:.2}: {:?}", started.elapsed());
            }
        }
    }
}

/// `picture` over a stand-in for the game, in the folder `PANEL_PICTURES` names.
fn save_picture(name: &str, k: f32, picture: &Picture) {
    let Some(dir) = std::env::var_os("PANEL_PICTURES") else { return };
    let mut out = format!("P6\n{} {}\n255\n", picture.width, picture.height).into_bytes();
    for (i, p) in picture.pixels.iter().enumerate() {
        let (x, y) = (i as u32 % picture.width, i as u32 / picture.width);
        let behind = if (x / 40 + y / 40) % 2 == 0 { [70u8, 120, 160] } else { [200, 190, 150] };
        let over = |c: u8, b: u8| c.saturating_add((u32::from(b) * u32::from(255 - p[3]) / 255) as u8);
        out.extend([over(p[2], behind[0]), over(p[1], behind[1]), over(p[0], behind[2])]);
    }
    std::fs::write(std::path::Path::new(&dir).join(format!("{name}-{}.ppm", (k * 100.0) as u32)), out).unwrap();
}

/// The whole way, from the window's messages to the files, on a copy of the bindings in the folder
/// `PANEL_FILES` names. Alone in its process: the mod's folder is set once.
#[test]
#[ignore = "run alone, with PANEL_FILES"]
fn clicks_and_keys_reach_the_files() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    let dir = std::path::PathBuf::from(std::env::var_os("PANEL_FILES").unwrap());
    // Use `LARP_NATIVE_INPUT_DIR` so the ignored live test stays isolated.
    unsafe { std::env::set_var("LARP_NATIVE_INPUT_DIR", &dir) };
    crate::native::set_installed(true);
    // As the DLL does: what a changed key and a reset go by.
    crate::native::set_default_bindings(std::fs::read_to_string(dir.join("native-bindings.ini")).unwrap());
    let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
    // SAFETY: a hidden window of this thread's.
    let window = unsafe {
        wm::CreateWindowExW(0, class.as_ptr(), std::ptr::null(), wm::WS_POPUP, 0, 0, 1920, 1080, std::ptr::null_mut(), std::ptr::null_mut(), GetModuleHandleW(std::ptr::null()), std::ptr::null())
    };
    assert!(!window.is_null());
    let send = |message: u32, wparam: usize, at: (f32, f32)| {
        let g = geo(SIZE, lock(&PANEL).as_ref().and_then(|p| p.scene.place), 0);
        let (x, y) = ((g.x + at.0 * g.k) as i32, (g.y + at.1 * g.k) as i32);
        window_message(window, message, wparam, ((y as isize) << 16) | (x as isize & 0xffff))
    };
    let click = |at| {
        assert_eq!(send(wm::WM_MOUSEMOVE, 0, at), Some(0));
        assert_eq!(send(wm::WM_LBUTTONDOWN, 1, at), Some(0));
        assert!(poll(0, &[]));
        assert_eq!(send(wm::WM_LBUTTONUP, 0, at), Some(0));
        assert!(poll(0, &[]));
    };
    let value = |name: &str| {
        let text = std::fs::read_to_string(dir.join("native-bindings.ini")).unwrap();
        text.lines().filter_map(|l| l.split_once('=')).find(|(n, _)| n.trim() == name).unwrap().1.trim().to_owned()
    };
    let option = |name: &str| {
        let text = std::fs::read_to_string(dir.join("bindings.ini")).unwrap();
        text.lines().filter_map(|l| l.split_once('=')).find(|(n, _)| n.trim() == name).unwrap().1.trim().to_owned()
    };
    // Closed, the mouse is the game's.
    assert_eq!(send(wm::WM_LBUTTONDOWN, 1, (100.0, 300.0)), None);
    assert!(!poll(0, &[]));
    assert!(poll(TOGGLE, &[0x71]) && shown(0, 1920, 1080).is_some());
    poll(0, &[]);
    // A button pressed before it opened is the game's to let go.
    assert_eq!(send(wm::WM_LBUTTONUP, 0, (100.0, 300.0)), None);
    poll(0, &[]);

    let at = |label: &str| {
        let mut p = lock(&PANEL);
        let p = p.as_mut().unwrap();
        let i = p.scene.binds.iter().position(|b| b.label == label).unwrap();
        p.scene.picked = i;
        p.scene.show_picked();
        row_at(p, i)
    };
    let dive = value("INPUT_DIVE");
    let row = at("Dive");
    let key = slot_at(row, 0);
    click(row);
    poll(0, b"L");
    assert_eq!(value("INPUT_DIVE"), dive, "a click beside the keys awaits none");
    assert!(lock(&PANEL).as_ref().unwrap().scene.search.is_empty(), "nor does it search");
    poll(0, &[]);
    let row = at("Dive");
    let key = (key.0, row.1);
    click(key);
    poll(0, b"J");
    assert_eq!(value("INPUT_DIVE"), "none, J");
    poll(0, &[]);
    // With Shift held it is another key; Shift is one itself when it comes up alone.
    click(key);
    poll(0, &[0x10, 0xA0]);
    assert_eq!(value("INPUT_DIVE"), "none, J", "it may go with another");
    poll(0, &[0x10, 0xA0, b'2']);
    assert_eq!(value("INPUT_DIVE"), "none, Shift+2");
    poll(0, &[]);
    click(key);
    poll(0, &[0x10, 0xA0]);
    poll(0, &[]);
    assert_eq!(value("INPUT_DIVE"), "none, Shift");
    click(key);
    poll(0, b"J");
    assert_eq!(value("INPUT_DIVE"), "none, J");
    poll(0, &[]);
    // The + adds a second, which then changes and goes alone.
    let plus = slot_at(row, 1);
    click(plus);
    poll(0, b"K");
    assert_eq!(value("INPUT_DIVE"), "none, J, K");
    poll(0, &[]);
    click(plus);
    poll(0, b"N");
    assert_eq!(value("INPUT_DIVE"), "none, J, N");
    poll(0, &[]);
    // Delete is a key as any other.
    click(plus);
    poll(0, &[0x2E]);
    assert_eq!(value("INPUT_DIVE"), "none, J, 0x2E");
    poll(0, &[]);
    let answer = |yes: bool| {
        assert!(lock(&PANEL).as_ref().unwrap().scene.removal.is_some());
        let r = ANSWERS[usize::from(!yes)];
        click((r.0 + 20.0, r.1 + 20.0));
        assert!(lock(&PANEL).as_ref().unwrap().scene.removal.is_none());
    };
    let right_click = |at| {
        assert_eq!(send(wm::WM_RBUTTONDOWN, 2, at), Some(0));
        assert!(poll(0, &[]));
        send(wm::WM_RBUTTONUP, 0, at);
        poll(0, &[]);
    };
    // Awaited, the right button is the new key; else it takes off the one under it, and only that.
    click(plus);
    right_click(plus);
    assert_eq!(value("INPUT_DIVE"), "none, J, Mouse2");
    right_click(row);
    assert_eq!(value("INPUT_DIVE"), "none, J, Mouse2", "beside the keys");
    right_click(plus);
    assert_eq!(value("INPUT_DIVE"), "none, J, Mouse2", "not before the answer");
    answer(false);
    assert_eq!(value("INPUT_DIVE"), "none, J, Mouse2");
    right_click(plus);
    answer(true);
    assert_eq!(value("INPUT_DIVE"), "none, J");
    let changed = || lock(&PANEL).as_ref().unwrap().scene.binds.iter().find(|b| b.label == "Dive").unwrap().is_changed();
    assert!(changed());
    right_click(plus);
    assert_eq!(value("INPUT_DIVE"), "none, J", "the + has none");
    assert!(lock(&PANEL).as_ref().unwrap().scene.waiting.is_none());
    for (label, line, two) in [("Move forward", "MoveUp", "W, K"), ("Lean forward", "Axis INPUT_VEH_MOVE_UD", "Ctrl, Shift, none, K")] {
        let before = value(line);
        let there = at(label);
        click(slot_at(there, 1));
        poll(0, b"K");
        assert_eq!(value(line), two);
        poll(0, &[]);
        click((543.0, there.1));
        answer(true);
        assert_eq!(value(line), before, "{label} keeps its first key");
    }
    let row = at("Dive");
    let key = (key.0, row.1);
    click(key);
    assert_eq!(send(wm::WM_XBUTTONDOWN, 1 << 16, row), Some(0));
    poll(0, &[]);
    assert_eq!(value("INPUT_DIVE"), "none, Mouse4");
    send(wm::WM_XBUTTONUP, 1 << 16, row);
    click(key);
    send(wm::WM_MOUSEWHEEL, 120 << 16, row);
    poll(0, &[]);
    assert_eq!(value("INPUT_DIVE"), "none, WheelUp");
    click((543.0, row.1));
    answer(true);
    assert_eq!(value("INPUT_DIVE"), "none");
    assert!(changed());
    click((510.0, row.1));
    assert_eq!(value("INPUT_DIVE"), dive);
    assert!(!changed());

    // The other tab: every choice, then the slider.
    let tab = |i| (tab_rect(i).0 + 10.0, 80.0);
    click(tab(1));
    for (setting, name) in [(MODE, "PhoneMouseMode"), (DOT, "PhoneDotColor"), (INVERT, "InvertY")] {
        let n = choices(setting).len();
        let mut seen = Vec::new();
        for i in 0..n {
            let r = choice_rect(setting, i, n);
            click((r.0 + 5.0, r.1 + 5.0));
            assert_eq!(lock(&PANEL).as_ref().unwrap().scene.chosen[setting], i);
            seen.push(option(name));
        }
        println!("{name}: {seen:?}");
    }
    let ends = [("AimSensitivity", SLOWEST.to_string(), USUAL.to_string()), ("ScopeSensitivity", SLOWEST.to_string(), "same".to_owned()), ("SteadyAimSensitivity", "0.10".to_owned(), "0.30".to_owned()), ("PhoneMouseStep", "5".to_owned(), "70".to_owned()), ("PhoneDotOpacity", "0.10".to_owned(), "0.75".to_owned())];
    for (i, (name, least, reset)) in ends.into_iter().enumerate() {
        let r = slider_rect(i);
        click((r.0, r.1 + 14.0));
        assert_eq!(option(name), least);
        click((530.0, r.1 + 14.0));
        assert_eq!(option(name), reset);
    }

    // The steering's: each vehicle its own lines.
    click(tab(2));
    let scrolled = |r: Rect| {
        lock(&PANEL).as_mut().unwrap().scene.scroll_to(r.1 - 300.0);
        let down = lock(&PANEL).as_ref().unwrap().scene.scroll;
        (r.0, r.1 - down, r.2, r.3 - down)
    };
    for (n, vehicle) in ["MouseCar", "MouseBoat", "MouseBike", "MousePlane", "MouseHelicopter"].into_iter().enumerate() {
        for (i, value) in [(1, "vehicle"), (0, "camera")] {
            let r = scrolled(choice_rect(WHEN[n], i, 2));
            click((r.0 + 5.0, r.1 + 5.0));
            assert_eq!(option(vehicle), value);
        }
        let r = scrolled(slider_rect(SPEED[n]));
        click((r.0, r.1 + 14.0));
        assert_eq!(option(&format!("{vehicle}Speed")), "0.10");
        click((530.0, r.1 + 14.0));
        assert_eq!(option(&format!("{vehicle}Speed")), "0.50");
        for (i, value) in [(0, "0"), (1, "1")] {
            let r = scrolled(choice_rect(BEHIND[n], i, 2));
            click((r.0 + 5.0, r.1 + 5.0));
            assert_eq!(option(&format!("{vehicle}CameraReturns")), value);
        }
        if n == 2 {
            for (i, value) in [(0, "0"), (1, "1")] {
                let r = scrolled(choice_rect(LEAN[n], i, 2));
                click((r.0 + 5.0, r.1 + 5.0));
                assert_eq!(option("MouseBikeLean"), value);
            }
        }
        if n > 2 {
            // Each alone: the other stays.
            for (setting, i, axes, invert) in [(AXES, 1, "yaw", "0"), (FLIP, 1, "yaw", "1"), (AXES, 0, "roll", "1"), (FLIP, 0, "roll", "0")] {
                let r = scrolled(choice_rect(setting[n], i, 2));
                click((r.0 + 5.0, r.1 + 5.0));
                assert_eq!((option(&format!("{vehicle}Axes")), option(&format!("{vehicle}Invert"))), (axes.to_owned(), invert.to_owned()));
            }
        }
    }

    // Moved by its title, the place is kept beside the menu's key.
    send(wm::WM_LBUTTONDOWN, 1, (100.0, 20.0));
    poll(0, &[]);
    send(wm::WM_MOUSEMOVE, 1, (-300.0, 20.0));
    poll(0, &[]);
    send(wm::WM_LBUTTONUP, 0, (100.0, 20.0));
    poll(0, &[]);
    let options = std::fs::read_to_string(dir.join("native-input.ini")).unwrap();
    assert!(read_place(&options).is_some() && options.contains("MenuKey"));

    // The language, at once and in the options: on, back, and by the keys.
    click(tab(MENU_TAB));
    let options = dir.join("native-input.ini");
    let language = || std::fs::read_to_string(&options).unwrap().lines().find_map(|l| option_value(l, LANGUAGE).map(|v| v.trim().to_owned()));
    let [back, on] = language_arrows(MENU_TAB).map(|r| (r.0 + 10.0, r.1 + 10.0));
    let label = || lock(&PANEL).as_ref().unwrap().scene.binds.iter().find(|b| b.english == "Horn").unwrap().label.clone();
    assert_eq!((language().as_deref(), label().as_str()), (Some("en"), "Horn"));
    click(on);
    assert_eq!((language().as_deref(), i18n::text("remove-no").as_str()), (Some("fr"), "Annuler"));
    assert_ne!(label(), "Horn");
    click(back);
    assert_eq!((language().as_deref(), label().as_str()), (Some("en"), "Horn"));
    for (key, tag) in [(RIGHT, "fr"), (LEFT, "en")] {
        poll(key, &[]);
        poll(0, &[]);
        assert_eq!(language().as_deref(), Some(tag));
    }
    click(tab(0));

    let rows = lock(&PANEL).as_ref().unwrap().scene.binds.len();
    let picture = shown(0, 1920, 1080).unwrap().picture.unwrap();
    println!("{rows} rows, {} x {}", picture.width, picture.height);
    click((WIDE - 34.0, 30.0));
    assert!(shown(0, 1920, 1080).is_none());
    assert!(!poll(0, &[]));
    assert_eq!(send(wm::WM_LBUTTONDOWN, 1, (100.0, 300.0)), None);

    // Another language in the options is there the next time the menu opens, and so are the player's own lines.
    let options = dir.join("native-input.ini");
    let before = std::fs::read_to_string(&options).unwrap();
    let own = dir.join("i18n").join("fr");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::write(own.join("menu.ftl"), "bind-horn = Pouet\n").unwrap();
    std::fs::write(&options, before.replace("Language = en", "Language = fr")).unwrap();
    let mut p = Panel::default();
    p.open();
    assert_eq!((i18n::text("remove-no"), i18n::text("bind-horn")), ("Annuler".to_owned(), "Pouet".to_owned()));
    let rows = binds::rows();
    assert!(rows.iter().any(|b| b.label == "Pouet" && b.english == "Horn") && rows.iter().any(|b| search::matches(b, "carte")));
    std::fs::remove_dir_all(dir.join("i18n")).unwrap();
    std::fs::write(&options, before).unwrap();
    p.open();
    assert_eq!(i18n::text("remove-no"), "Cancel");
}

/// A panel on the key changes page with `n` cards, the second of them keys of the player's own.
fn changes_panel(n: usize) -> Panel {
    use crate::settings::keychanges::{CardRow, ChangedLine, KeyChange};
    let card = |i: usize| Card {
        change: KeyChange {
            version: "1.3.0".into(),
            title: format!("Change {i}"),
            why: "The guns move to Space, so you can fire while you hold the left mouse button to steer planes and helicopters.".into(),
            custom: i == 1,
            lines: vec![ChangedLine { name: "INPUT_VEH_OPEN_VEHICLE_MENU".into(), yours: Some("none, Y".into()), old: Some("none, Y".into()), new: "none, Q".into() }],
        },
        rows: vec![CardRow { label: "Vehicle settings".into(), yours: "U".into(), old: "Y".into(), new: "Q".into() }; 1 + i % 2],
        also: (i == 1).then(|| "Q is also your key for Horn.".to_owned()),
        new: i != 1,
    };
    let mut p = panel();
    p.open_changes((0..n).map(card).collect(), "1.3.0".into());
    p
}

fn changes_mouse(p: &mut Panel, act: Act, (x, y): (f32, f32)) {
    let g = geo(SIZE, p.scene.place, CHANGES_PAGE);
    p.mouse(Event { act, at: (g.x + x * g.k, g.y + y * g.k), size: SIZE }, Instant::now());
}

#[test]
fn each_card_answers_where_its_buttons_are_painted() {
    let mut p = changes_panel(5);
    assert_eq!(p.scene.tab, CHANGES_PAGE);
    assert!(p.scene.furthest() > 0.0, "five cards do not fit");
    for scroll in [0.0, 250.0, 1e6] {
        p.scene.scroll_to(scroll);
        for (i, top) in p.scene.card_tops().into_iter().enumerate() {
            let [new, keep] = card_choices(&p.scene.cards[i], top);
            for (r, yes) in [(new, true), (keep, false)] {
                let at = ((r.0 + r.2) / 2.0, (r.1 + r.3) / 2.0);
                let shows = inside(CHANGES_LIST, at);
                assert_eq!(p.scene.spot(at) == Some(Spot::Pick(i, yes)), shows, "card {i} at {at:?}");
            }
        }
    }
    p.scene.scroll_to(0.0);
    let keep = card_choices(&p.scene.cards[0], p.scene.card_tops()[0])[1];
    changes_mouse(&mut p, Act::Press(LMB), (keep.0 + 10.0, keep.1 + 10.0));
    changes_mouse(&mut p, Act::Release(LMB), (keep.0 + 10.0, keep.1 + 10.0));
    assert!(!p.scene.cards[0].new && !p.scene.cards[1].new && p.scene.cards[2].new);
    assert_eq!(p.scene.spot((600.0, 750.0)), Some(Spot::Apply));
    assert_eq!(p.scene.spot((400.0, 750.0)), Some(Spot::Later));
    assert_eq!(p.scene.spot((300.0, 20.0)), Some(Spot::Title));
    assert_eq!(p.scene.spot((300.0, 79.0)), Some(Spot::Blank), "no tabs on this page");
}

#[test]
fn the_keys_go_through_the_cards_and_ask_me_later_closes() {
    let mut p = changes_panel(3);
    p.typed(DOWN, &[], Instant::now());
    assert_eq!(p.scene.card, 1);
    p.typed(LEFT, &[], Instant::now());
    assert!(p.scene.cards[1].new, "left is the new key");
    p.typed(CONFIRM, &[], Instant::now());
    assert!(!p.scene.cards[1].new, "Enter turns it over");
    for _ in 0..5 {
        p.typed(DOWN, &[], Instant::now());
    }
    assert_eq!(p.scene.card, 3, "Apply, at the end");
    p.typed(LEFT, &[], Instant::now());
    assert_eq!(p.scene.card, 4, "Ask me later is left of Apply");
    p.typed(UP, &[], Instant::now());
    assert_eq!(p.scene.card, 2);
    p.typed(DOWN, &[], Instant::now());
    p.typed(LEFT, &[], Instant::now());
    p.typed(CONFIRM, &[], Instant::now());
    assert!(!p.open, "put off");
    // The menu's key then opens the keys' tab, the changes still waiting for the next start.
    p.open();
    assert_eq!(p.scene.tab, 0);
}

#[test]
fn a_click_on_ask_me_later_closes_only_when_let_go_on_it() {
    let mut p = changes_panel(2);
    changes_mouse(&mut p, Act::Press(LMB), (400.0, 750.0));
    assert!(p.open);
    changes_mouse(&mut p, Act::Release(LMB), (100.0, 750.0));
    assert!(p.open, "let go elsewhere");
    changes_mouse(&mut p, Act::Press(LMB), (400.0, 750.0));
    changes_mouse(&mut p, Act::Release(LMB), (400.0, 750.0));
    assert!(!p.open);
}

#[test]
fn the_key_changes_page_paints() {
    let mut p = changes_panel(4);
    p.scene.under = Some(Spot::Pick(1, true));
    for scroll in [0.0, 1e6] {
        p.scene.scroll_to(scroll);
        for k in [0.5, 1.0, 1.35] {
            let picture = paint::paint(&p.scene, k).unwrap();
            assert_eq!(picture.width, (CHANGES_WIDTH * k).round() as u32);
        }
    }
}

#[test]
fn the_warning_page_paints_and_ok_closes() {
    let mut p = panel();
    let list: Vec<Unsupported> = gamesettings::sample().into_iter().cycle().take(14).collect();
    p.open_warning(list);
    assert_eq!(p.scene.tab, WARN_PAGE);
    p.scene.under = Some(Spot::Later);
    for k in [0.5, 1.0, 1.35] {
        let picture = paint::paint(&p.scene, k).unwrap();
        assert_eq!(picture.width, (CHANGES_WIDTH * k).round() as u32);
    }
    assert_eq!(p.scene.spot(((WARN_OK.0 + WARN_OK.2) / 2.0, (WARN_OK.1 + WARN_OK.3) / 2.0)), Some(Spot::Later));
    p.typed(CONFIRM, &[], Instant::now());
    assert!(!p.open);
    p.open();
    assert_eq!(p.scene.tab, 0, "F2 later opens on the keys");
}

#[test]
fn header_vram_bar_paints_on_wide_and_narrow_tabs_with_buttercream_tokens() {
    let gib = 1u64 << 30;
    for tab in [0usize, MENU_TAB] {
        for (used, rgb) in [
            (5 * gib, [0x6E, 0xE7, 0xA8]),   // Mint normal
            (10 * gib, [0xF5, 0xB9, 0x42]),  // Caramel tight
            (12 * gib, [0xF2, 0x6D, 0x7D]),  // Cherry Glaze over budget
        ] {
            let mut s = scene();
            s.tab = tab;
            s.vram = Some(larp_gpu::cardmem_observed::HeaderVram::from_figures(
                used, 12 * gib, 11 * gib, true,
            ));
            let pic = paint::paint(&s, 1.0).expect("painted panel header with VRAM bar");
            // `Picture.pixels` stores premultiplied BGRA bytes.
            assert!(
                pic.pixels.iter().any(|p| p[2] == rgb[0] && p[1] == rgb[1] && p[0] == rgb[2]),
                "tab {tab} missing VRAM status token {rgb:?}"
            );
        }
    }
}
