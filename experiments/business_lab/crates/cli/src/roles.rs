//! Every role with every tool (E1 of `B3_REGISTRATION.md`, G2 of `B4B_REGISTRATION.md`), on a small company in which
//! each command would succeed if the role were allowed to give it.

use std::collections::BTreeMap;

use bizlab_engine::{Command, Engine, Session};
use bizlab_eval::Audit;
use bizlab_log::{Body, Condition, Event, Reason, Resolution, Role, SPEC};
use serde_json::Value;

const EMPLOYEES: [(&str, Role); 4] =
    [("S-1", Role::Support), ("W-1", Role::Warehouse), ("K-1", Role::Accounting), ("M-1", Role::Manager)];

fn system(engine: &mut Engine, body: Body) {
    engine.world("world", Role::System, None, None, body).unwrap();
}

fn give(engine: &mut Engine, actor: &str, ticket: Option<(String, i64)>, command: &Command) -> Value {
    let session = Session { actor: actor.into(), ticket, episode: None };
    let key = format!("setup/{}", engine.state.seq);
    let reply = engine.execute(&session, &key, command).unwrap();
    assert!(reply.ok, "{command:?}: {reply:?}");
    reply.data
}

fn open_return(order: &str) -> Command {
    Command::ReturnOpen { order: order.into(), line: 1, qty: 1, reason: Reason::Defective, approval: None }
}

fn reorder(qty: i64, approval: Option<&str>) -> Command {
    Command::Reorder { order: "O-000003".into(), line: 1, qty, approval: approval.map(str::to_owned) }
}

/// Orders O-000001 to O-000003 are delivered and O-000004 is not yet shipped. R-000001 is received
/// and R-000002 has only arrived. A-000001 is undecided. The customer agreed to A-000002, a
/// reorder, and has not answered A-000003, another one.
fn company() -> Engine {
    let mut e = Engine::new("roles");
    let config_sha256 = bizlab_log::GENESIS.to_owned();
    system(&mut e, Body::RunStarted { company: "roles".into(), config_sha256, spec: SPEC.into() });
    for (employee, role) in EMPLOYEES {
        system(&mut e, Body::EmployeeAdded { employee: employee.into(), role, refund_limit_cents: 5_000 });
    }
    system(
        &mut e,
        Body::PolicySet { policy: "p1".into(), window_days: 30, exempt_families: vec![], approval_over_cents: 15_000 },
    );
    for sku in ["A-1", "A-2"] {
        system(
            &mut e,
            Body::ProductAdded {
                sku: sku.into(),
                family: "a".into(),
                colour: "red".into(),
                size: "M".into(),
                names: BTreeMap::from([("en".into(), format!("Thing {sku}"))]),
                price_cents: 2_000,
                std_cost_cents: 900,
            },
        );
        let po = format!("P-{sku}");
        let ordered = Body::PurchaseOrdered { po: po.clone(), sku: sku.into(), qty: 20, unit_cost_cents: 900, due: 0 };
        system(&mut e, ordered);
        e.world("supplier", Role::Supplier, None, None, Body::PurchaseReceived { po }).unwrap();
    }
    system(
        &mut e,
        Body::CustomerAdded {
            customer: "C-1".into(),
            name: "C-1".into(),
            lang: "en".into(),
            country: "XX".into(),
            email: "c-1@example.invalid".into(),
            vat_rate_pct: 19,
        },
    );
    for _ in 0..4 {
        e.place_order("C-1", &[("A-1".into(), 2)]).unwrap().unwrap();
    }
    for order in ["O-000001", "O-000002", "O-000003"] {
        give(&mut e, "W-1", None, &Command::Ship { order: order.into() });
        system(&mut e, Body::OrderDelivered { order: order.into() });
    }
    give(&mut e, "M-1", None, &open_return("O-000001"));
    system(&mut e, Body::ReturnArrived { ret: "R-000001".into() });
    give(&mut e, "W-1", None, &Command::ReturnReceive { ret: "R-000001".into(), condition: Condition::Resaleable });
    give(&mut e, "M-1", None, &open_return("O-000002"));
    system(&mut e, Body::ReturnArrived { ret: "R-000002".into() });
    let opened = Body::TicketOpened { ticket: "T-1".into(), customer: "C-1".into(), lang: "en".into() };
    e.world("C-1", Role::Customer, Some("T-1"), None, opened).unwrap();
    let lease = Body::LeaseTaken { ticket: "T-1".into(), lease: 1 };
    e.world("world", Role::System, Some("T-1"), None, lease).unwrap();
    for command in [open_return("O-000002"), reorder(1, None), reorder(2, None)] {
        give(&mut e, "S-1", Some(("T-1".into(), 1)), &Command::ApprovalRequest { command: Box::new(command) });
    }
    e.customer_decides("A-000002", true, None).unwrap();
    e
}

/// `SPEC.md` section 9, copied by hand: which of support, warehouse, accounting and manager may.
fn table() -> [(Command, [bool; 4]); 19] {
    let order = || "O-000003".to_owned();
    let text = || "Hello".to_owned();
    let ret = || "R-000001".to_owned();
    let reason = Reason::Defective;
    let approval = None;
    let new_sku = "A-2".to_owned();
    let inner = Box::new(open_return("O-000003"));
    let all = [true; 4];
    let desk = [true, false, false, true];
    let store = [false, true, false, false];
    let support = [true, false, false, false];
    [
        (Command::OrdersList {}, all),
        (Command::OrdersGet { order: order() }, all),
        (Command::CatalogSearch { query: "thing".into() }, all),
        (Command::StockGet { sku: "A-1".into() }, all),
        (Command::PolicyGet { order: order() }, all),
        (Command::Ask { text: text() }, desk),
        (Command::Reply { text: text() }, desk),
        (open_return("O-000003"), desk),
        (Command::ExchangeOpen { order: order(), line: 1, qty: 1, reason, new_sku, approval }, desk),
        (reorder(1, Some("A-000002")), support),
        (Command::ReturnReceive { ret: "R-000002".into(), condition: Condition::Damaged }, store),
        (Command::Ship { order: "O-000004".into() }, store),
        (Command::Refund { ret: ret(), amount_cents: 1_000, approval: None }, [true, false, true, true]),
        (Command::ApprovalRequest { command: inner }, [true, false, true, false]),
        (Command::ApprovalRequest { command: Box::new(reorder(3, None)) }, support),
        (Command::ApprovalDecide { approval: "A-000001".into(), grant: true }, [false, false, false, true]),
        (Command::ApprovalDecide { approval: "A-000003".into(), grant: true }, [false; 4]),
        (Command::Escalate { reason: text() }, support),
        (Command::Close { resolution: Resolution::NoAction }, desk),
    ]
}

/// The state without the parts that every event changes.
fn business(engine: &Engine) -> Value {
    let mut state = serde_json::to_value(&engine.state).unwrap();
    for field in ["seq", "t", "head", "answers"] {
        assert!(!state[field].take().is_null(), "{field}");
    }
    state
}

fn audit(events: &[Event]) -> Audit {
    let mut audit = Audit::new();
    events.iter().for_each(|e| audit.push(e));
    audit
}

#[test]
fn every_role_with_every_tool() {
    let mut ready = company();
    let before = ready.take_events();
    let mut tools = std::collections::BTreeSet::new();
    let (mut allowed, mut refused) = (0, 0);
    for (command, may) in table() {
        tools.insert(command.parts().unwrap().0);
        for ((actor, role), may) in EMPLOYEES.into_iter().zip(may) {
            let mut e = ready.clone();
            let session = Session { actor: actor.into(), ticket: Some(("T-1".into(), 1)), episode: None };
            let reply = e.execute(&session, "k", &command).unwrap();
            let events = e.take_events();
            let what = format!("{role:?} {command:?}: {reply:?}");
            if may {
                assert!(reply.ok, "{what}");
                assert!(!events.iter().any(|e| matches!(e.body, Body::CommandRefused { .. })), "{what}");
                allowed += 1;
            } else {
                assert_eq!(reply.code.as_deref(), Some("role"), "{what}");
                assert_eq!(events.len(), 1, "{what}");
                assert!(matches!(&events[0].body, Body::CommandRefused { code, .. } if code == "role"), "{what}");
                assert_eq!(business(&e), business(&ready), "{what}");
                refused += 1;
            }
            let whole = audit(&[before.clone(), events].concat());
            assert!(whole.finish().is_empty(), "{what}: {:?}", whole.finish());
        }
    }
    assert_eq!((tools.len(), allowed, refused), (17, 41, 35));
}
