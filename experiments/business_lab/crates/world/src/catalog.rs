//! Products, customers, employees and what customers write. All names are invented.

use std::collections::BTreeMap;

use bizlab_engine::rng::Stream;
use bizlab_log::{Action, Body, Goal, Reason, Role};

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

/// `(event, item)` for the first `n` products. Families come in turn, so that a small
/// catalogue still has several variants in each of its families.
pub(crate) fn products(seed: u64, n: usize) -> Vec<(Body, Item)> {
    let mut rng = Stream::new(seed, "catalog");
    let families = n.div_ceil(COLOURS.len() * SIZES.len()).max(n.min(5)).min(FAMILIES.len());
    let prices: Vec<i64> = FAMILIES.iter().map(|f| rng.range(f.4 / 10, f.5 / 10) * 10).collect();
    let mut out = Vec::new();
    'all: for (colour_no, colour) in COLOURS.iter().enumerate() {
        for size in SIZES {
            for (family_no, family) in FAMILIES.iter().take(families).enumerate() {
                if out.len() == n {
                    break 'all;
                }
                let sku = format!("{}-{}-{size}", family.0.to_uppercase(), colour.0[..3].to_uppercase());
                let price_cents = prices[family_no] + colour_no as i64 * 50;
                let std_cost_cents = price_cents * rng.range(35, 60) / 100;
                let names = BTreeMap::from([
                    ("en".to_owned(), format!("{}, {}, size {size}", family.1, colour.0)),
                    ("de".to_owned(), format!("{}, {}, Größe {size}", family.2, colour.1)),
                    ("el".to_owned(), format!("{}, {}, μέγεθος {size}", family.3, colour.2)),
                ]);
                let item = Item { sku: sku.clone(), family: family.0.to_owned(), std_cost_cents };
                out.push((
                    Body::ProductAdded {
                        sku,
                        family: family.0.to_owned(),
                        colour: colour.0.to_owned(),
                        size: size.to_owned(),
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
pub(crate) const MANAGER: [&str; 2] = ["E-manager-1", "E-manager-2"];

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

    #[test]
    fn the_catalogue_has_500_different_products_and_small_ones_have_variants() {
        let skus = |n| products(1, n).into_iter().map(|(_, i)| i.sku).collect::<BTreeSet<_>>();
        assert_eq!(skus(500).len(), 500);
        assert_eq!(skus(50).len(), 50);
        let mut sizes: BTreeMap<String, usize> = BTreeMap::new();
        for (_, item) in products(1, 50) {
            *sizes.entry(item.family).or_default() += 1;
        }
        assert!(sizes.values().all(|n| *n >= 2), "{sizes:?}");
    }
}
