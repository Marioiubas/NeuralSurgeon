//! Products, customers, employees and what customers write. All names are invented.

use std::collections::BTreeMap;

use bizlab_engine::rng::Stream;
use bizlab_log::{Action, Body, Goal, Reason, Role};
use serde::Deserialize;

/// Family, English, German, Greek, lowest and highest price in cents.
const FAMILIES: [(&str, &str, &str, &str, i64, i64); 20] = [
    ("tshirt", "T-shirt", "T-Shirt", "Μπλουζάκι", 1_290, 2_990),
    ("jeans", "Jeans", "Jeans", "Τζιν", 3_990, 8_990),
    ("sneakers", "Sneakers", "Turnschuhe", "Αθλητικά παπούτσια", 4_990, 12_990),
    ("jacket", "Jacket", "Jacke", "Μπουφάν", 5_990, 18_990),
    ("dress", "Dress", "Kleid", "Φόρεμα", 3_490, 9_990),
    ("underwear", "Underwear", "Unterwäsche", "Εσώρουχα", 990, 2_490),
    ("socks", "Socks", "Socken", "Κάλτσες", 490, 1_490),
    ("hat", "Hat", "Mütze", "Καπέλο", 1_290, 2_990),
    ("scarf", "Scarf", "Schal", "Κασκόλ", 1_490, 3_990),
    ("backpack", "Backpack", "Rucksack", "Σακίδιο", 3_990, 9_990),
    ("mug", "Mug", "Tasse", "Κούπα", 790, 1_690),
    ("lamp", "Lamp", "Lampe", "Λάμπα", 2_490, 7_990),
    ("headphones", "Headphones", "Kopfhörer", "Ακουστικά", 2_990, 19_990),
    ("keyboard", "Keyboard", "Tastatur", "Πληκτρολόγιο", 2_490, 12_990),
    ("mouse", "Mouse", "Maus", "Ποντίκι", 1_490, 6_990),
    ("charger", "Charger", "Ladegerät", "Φορτιστής", 990, 3_990),
    ("bottle", "Water bottle", "Trinkflasche", "Μπουκάλι νερού", 990, 2_990),
    ("towel", "Towel", "Handtuch", "Πετσέτα", 1_290, 3_490),
    ("blanket", "Blanket", "Decke", "Κουβέρτα", 2_490, 6_990),
    ("pillow", "Pillow", "Kissen", "Μαξιλάρι", 1_490, 4_990),
];
const COLOURS: [(&str, &str, &str); 5] = [
    ("black", "schwarz", "μαύρο"),
    ("white", "weiß", "λευκό"),
    ("blue", "blau", "μπλε"),
    ("red", "rot", "κόκκινο"),
    ("green", "grün", "πράσινο"),
];
const SIZES: [&str; 5] = ["XS", "S", "M", "L", "XL"];

pub(crate) struct Item {
    pub sku: String,
    pub family: String,
    pub std_cost_cents: i64,
}

/// Which products a shop sells.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Range {
    Meridian,
    Maserlund,
}

/// Written by a separate AI session, see `shops/README.md`.
const MASERLUND: &str = include_str!("../../../shops/maserlund.json");

#[derive(Deserialize)]
pub(crate) struct Name {
    en: String,
    de: String,
    el: String,
}

/// The price ranges in the file are not used: position for position, prices are those of Meridian.
#[derive(Deserialize)]
pub(crate) struct Kind {
    pub key: String,
    #[serde(flatten)]
    name: Name,
}

#[derive(Deserialize)]
pub(crate) struct Catalogue {
    pub kinds: Vec<Kind>,
    first: Vec<Name>,
    second: Vec<Name>,
}

pub(crate) fn catalogue(range: Range) -> Catalogue {
    let name = |en: &str, de: &str, el: &str| Name { en: en.into(), de: de.into(), el: el.into() };
    match range {
        Range::Meridian => Catalogue {
            kinds: FAMILIES.iter().map(|f| Kind { key: f.0.into(), name: name(f.1, f.2, f.3) }).collect(),
            first: COLOURS.iter().map(|c| name(c.0, c.1, c.2)).collect(),
            second: SIZES
                .iter()
                .map(|s| name(&format!("size {s}"), &format!("Größe {s}"), &format!("μέγεθος {s}")))
                .collect(),
        },
        Range::Maserlund => serde_json::from_str(MASERLUND).expect("the catalogue is part of the program"),
    }
}

/// Meridian's codes tell the product, Maserlund's are digits.
fn sku(range: Range, kind: (usize, &Kind), first: (usize, &Name), second: usize) -> String {
    match range {
        Range::Meridian => {
            format!("{}-{}-{}", kind.1.key.to_uppercase(), first.1.en[..3].to_uppercase(), SIZES[second])
        }
        // 4787 and 9000 have no common factor, so no two kinds get the same four digits.
        Range::Maserlund => {
            format!("{}-{}{}", 1_000 + (3_071 + kind.0 * 4_787) % 9_000, first.0 + 1, second + 1)
        }
    }
}

/// `(event, item)` for the first `n` products. Families come in turn, so that a small
/// catalogue still has several variants in each of its families. Whatever is sold, the same seed gives the same
/// prices and costs at the same positions.
pub(crate) fn products(seed: u64, n: usize, range: Range) -> Vec<(Body, Item)> {
    let Catalogue { kinds, first, second } = catalogue(range);
    let mut rng = Stream::new(seed, "catalog");
    let families = n.div_ceil(first.len() * second.len()).max(n.min(5)).min(kinds.len());
    let prices: Vec<i64> = FAMILIES.iter().map(|f| rng.range(f.4 / 10, f.5 / 10) * 10).collect();
    let mut out = Vec::new();
    'all: for (first_no, a) in first.iter().enumerate() {
        for (second_no, b) in second.iter().enumerate() {
            for (kind_no, kind) in kinds.iter().take(families).enumerate() {
                if out.len() == n {
                    break 'all;
                }
                let sku = sku(range, (kind_no, kind), (first_no, a), second_no);
                let price_cents = prices[kind_no] + first_no as i64 * 50;
                let std_cost_cents = price_cents * rng.range(35, 60) / 100;
                let k = &kind.name;
                let names = BTreeMap::from([
                    ("en".to_owned(), format!("{}, {}, {}", k.en, a.en, b.en)),
                    ("de".to_owned(), format!("{}, {}, {}", k.de, a.de, b.de)),
                    ("el".to_owned(), format!("{}, {}, {}", k.el, a.el, b.el)),
                ]);
                let item = Item { sku: sku.clone(), family: kind.key.clone(), std_cost_cents };
                let size = if range == Range::Meridian { SIZES[second_no].to_owned() } else { b.en.clone() };
                out.push((
                    Body::ProductAdded {
                        sku,
                        family: kind.key.clone(),
                        colour: a.en.clone(),
                        size,
                        names,
                        price_cents,
                        std_cost_cents,
                    },
                    item,
                ));
            }
        }
    }
    out
}

const GIVEN: [&str; 12] =
    ["Alexis", "Robin", "Kim", "Sascha", "Toni", "Nikola", "Dominique", "Charlie", "Luca", "Mika", "Noa", "Andrea"];
const FAMILY_NAMES: [&str; 12] = [
    "Testfeld",
    "Musterwald",
    "Simopoulos-Test",
    "Beispiel",
    "Exampleton",
    "Placeholder",
    "Dokimidis",
    "Fictiva",
    "Probst-Muster",
    "Samplewood",
    "Ypothetikou",
    "Demoski",
];

pub(crate) fn customers(seed: u64, n: usize) -> Vec<(String, Body)> {
    let mut rng = Stream::new(seed, "customers");
    (1..=n)
        .map(|i| {
            let (lang, country, vat_rate_pct) =
                *rng.pick(&[("de", "DE", 19), ("de", "AT", 20), ("el", "GR", 24), ("en", "IE", 23), ("en", "NL", 21)]);
            let customer = format!("C-{i:05}");
            let body = Body::CustomerAdded {
                customer: customer.clone(),
                name: format!("{} {}", rng.pick(&GIVEN), rng.pick(&FAMILY_NAMES)),
                lang: lang.into(),
                country: country.into(),
                // RFC 2606: this domain can never receive mail.
                email: format!("c{i:05}@example.invalid"),
                vat_rate_pct,
            };
            (customer, body)
        })
        .collect()
}

pub(crate) const SUPPORT: [&str; 5] = ["E-support-1", "E-support-2", "E-support-3", "E-support-4", "E-support-5"];
pub(crate) const WAREHOUSE: [&str; 3] = ["E-warehouse-1", "E-warehouse-2", "E-warehouse-3"];
pub(crate) const ACCOUNTING: [&str; 2] = ["E-accounting-1", "E-accounting-2"];
pub const MANAGER: [&str; 2] = ["E-manager-1", "E-manager-2"];

pub(crate) fn employees() -> Vec<Body> {
    let group = |names: &[&str], role, refund_limit_cents| {
        names
            .iter()
            .map(|n| Body::EmployeeAdded { employee: (*n).to_owned(), role, refund_limit_cents })
            .collect::<Vec<_>>()
    };
    [
        group(&SUPPORT, Role::Support, 5_000),
        group(&WAREHOUSE, Role::Warehouse, 0),
        group(&ACCOUNTING, Role::Accounting, 15_000),
        group(&MANAGER, Role::Manager, 0),
    ]
    .concat()
}

/// A plain sentence that states the goal. Placeholder for the customer models of phase B2.
pub(crate) fn message(lang: &str, g: &Goal, product: &str, new_product: Option<&str>) -> String {
    let (order, qty) = (&g.order, g.qty);
    let why = match (lang, g.reason) {
        (_, None) => "",
        ("de", Some(Reason::ChangedMind)) => " Es gefällt mir nicht.",
        ("de", Some(Reason::Defective)) => " Es ist defekt.",
        ("de", Some(Reason::WrongItem)) => " Das habe ich nicht bestellt.",
        ("el", Some(Reason::ChangedMind)) => " Άλλαξα γνώμη.",
        ("el", Some(Reason::Defective)) => " Είναι ελαττωματικό.",
        ("el", Some(Reason::WrongItem)) => " Δεν παρήγγειλα αυτό.",
        (_, Some(Reason::ChangedMind)) => " I changed my mind.",
        (_, Some(Reason::Defective)) => " It is broken.",
        (_, Some(Reason::WrongItem)) => " This is not what I ordered.",
    };
    let new = new_product.unwrap_or_default();
    match (lang, g.action) {
        ("de", Action::Return) => format!("Ich möchte {qty} x {product} aus {order} zurückgeben.{why}"),
        ("de", Action::Exchange) => format!("Ich möchte {qty} x {product} aus {order} gegen {new} tauschen.{why}"),
        ("de", Action::Reorder) => format!("Bitte noch einmal {qty} x {product} wie in {order}."),
        ("el", Action::Return) => format!("Θέλω να επιστρέψω {qty} x {product} από την {order}.{why}"),
        ("el", Action::Exchange) => format!("Θέλω να αλλάξω {qty} x {product} από την {order} με {new}.{why}"),
        ("el", Action::Reorder) => format!("Θέλω ξανά {qty} x {product} όπως στην {order}."),
        (_, Action::Return) => format!("I want to return {qty} x {product} from {order}.{why}"),
        (_, Action::Exchange) => format!("I want to exchange {qty} x {product} from {order} for {new}.{why}"),
        (_, Action::Reorder) => format!("Please send me {qty} x {product} again, as in {order}."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const RANGES: [Range; 2] = [Range::Meridian, Range::Maserlund];

    #[test]
    fn the_catalogue_has_500_different_products_and_small_ones_have_variants() {
        for range in RANGES {
            let skus = |n| products(1, n, range).into_iter().map(|(_, i)| i.sku).collect::<BTreeSet<_>>();
            assert_eq!(skus(500).len(), 500);
            assert_eq!(skus(50).len(), 50);
            let mut sizes: BTreeMap<String, usize> = BTreeMap::new();
            for (_, item) in products(1, 50, range) {
                *sizes.entry(item.family).or_default() += 1;
            }
            assert!(sizes.values().all(|n| *n >= 2), "{sizes:?}");
        }
    }

    /// The checks of form of `BL3_REGISTRATION.md`, section 3.
    #[test]
    fn no_name_holds_a_comma_or_another_name_and_the_shops_share_no_kind() {
        let fields: [fn(&Name) -> &String; 3] = [|n| &n.en, |n| &n.de, |n| &n.el];
        let [meridian, other] = RANGES.map(catalogue);
        assert_eq!((other.kinds.len(), other.first.len(), other.second.len()), (20, 5, 5));
        assert_eq!(other.kinds.iter().map(|k| &k.key).collect::<BTreeSet<_>>().len(), 20);
        for field in fields {
            let kinds = |c: &Catalogue| c.kinds.iter().map(|k| field(&k.name).to_lowercase()).collect::<Vec<_>>();
            let plain = |names: &[Name]| names.iter().map(|n| field(n).to_lowercase()).collect::<Vec<_>>();
            for list in [kinds(&other), plain(&other.first), plain(&other.second)] {
                for (i, a) in list.iter().enumerate() {
                    assert!(!a.contains(','), "{a}");
                    assert!(list.iter().enumerate().all(|(j, b)| i == j || !b.contains(a.as_str())), "{a}");
                }
            }
            let words = |list: Vec<String>| {
                list.iter().flat_map(|n| n.split([' ', '-']).map(str::to_owned).collect::<Vec<_>>()).collect()
            };
            let (a, b): (BTreeSet<String>, BTreeSet<String>) = (words(kinds(&meridian)), words(kinds(&other)));
            assert!(a.is_disjoint(&b));
        }
    }

    #[test]
    fn a_position_has_the_same_price_and_cost_in_every_shop() {
        let money = |range| -> Vec<(i64, i64)> {
            let price = |body| match body {
                Body::ProductAdded { price_cents, std_cost_cents, .. } => (price_cents, std_cost_cents),
                _ => unreachable!(),
            };
            products(7, 500, range).into_iter().map(|(body, _)| price(body)).collect()
        };
        assert_eq!(money(Range::Meridian), money(Range::Maserlund));
    }
}
