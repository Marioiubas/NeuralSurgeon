//! Section 5: the posting that must follow an event.

use bizlab_log::LedgerEntry;

/// Account, debit, credit.
pub type Entry = (String, i128, i128);

/// `V(g, r)` of section 1. A rate of -100 or below has no meaning and gives 0.
pub fn vat(gross: i128, rate: i64) -> i128 {
    let rate = i128::from(rate);
    let base = rate + 100;
    if gross == 0 || base <= 0 {
        return 0;
    }
    gross.saturating_mul(rate).saturating_mul(2).saturating_add(base).div_euclid(2 * base)
}

/// Positive amounts are debits, negative ones credits, zeros are left out.
fn entries<const N: usize>(amounts: [(&str, i128); N]) -> Vec<Entry> {
    let mut out: Vec<Entry> = amounts
        .into_iter()
        .filter(|(_, a)| *a != 0)
        .map(|(account, a)| (account.to_owned(), a.max(0), a.saturating_neg().max(0)))
        .collect();
    out.sort();
    out
}

pub fn payment(amount: i64, rate: i64) -> Vec<Entry> {
    let a = i128::from(amount);
    let v = vat(a, rate);
    entries([("cash", a), ("sales", v.saturating_sub(a)), ("vat", v.saturating_neg())])
}

pub fn shipment(std: i128) -> Vec<Entry> {
    entries([("cogs", std), ("inventory", std.saturating_neg())])
}

pub fn receipt(std: i128, cost: i128) -> Vec<Entry> {
    entries([("inventory", std), ("payables", cost.saturating_neg()), ("variance", cost.saturating_sub(std))])
}

pub fn write_off(std: i128) -> Vec<Entry> {
    entries([("writeoff", std), ("inventory", std.saturating_neg())])
}

pub fn returned(std: i128, resaleable: bool) -> Vec<Entry> {
    let account = if resaleable { "inventory" } else { "writeoff" };
    entries([(account, std), ("cogs", std.saturating_neg())])
}

/// `left` is what is left of the order before this refund.
pub fn refund(amount: i64, left: i128, rate: i64) -> Vec<Entry> {
    let a = i128::from(amount);
    let v = vat(left, rate).saturating_sub(vat(left.saturating_sub(a), rate));
    entries([("vat", v), ("sales", a.saturating_sub(v)), ("cash", a.saturating_neg())])
}

/// Compares a posting with the expected one, in any order of entries. Without an expectation
/// (its cause could not be understood) a posting only has to balance.
pub fn check(expected: Option<&[Entry]>, got: &[LedgerEntry]) -> Result<(), String> {
    let mut got: Vec<Entry> =
        got.iter().map(|e| (e.account.clone(), e.debit_cents.into(), e.credit_cents.into())).collect();
    got.sort();
    let Some(expected) = expected else {
        let net = got.iter().fold(0i128, |sum, (_, d, c)| sum.saturating_add(d - c));
        return if net == 0 { Ok(()) } else { Err(format!("posting is unbalanced by {net}")) };
    };
    if got == expected { Ok(()) } else { Err(format!("posting is {}, expected {}", show(&got), show(expected))) }
}

fn show(entries: &[Entry]) -> String {
    let parts: Vec<String> = entries.iter().map(|(a, d, c)| format!("{a} {d}/{c}")).collect();
    format!("[{}]", parts.join(", "))
}
