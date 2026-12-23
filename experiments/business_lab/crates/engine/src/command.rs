//! Commands an employee can give, and who may give them (`SPEC.md`, sections 8 and 9).

use bizlab_log::{Condition, FormatError, Reason, Resolution, Role, digest};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", content = "args", deny_unknown_fields)]
pub enum Command {
    #[serde(rename = "orders.list")]
    OrdersList {},
    #[serde(rename = "orders.get")]
    OrdersGet { order: String },
    #[serde(rename = "catalog.search")]
    CatalogSearch { query: String },
    #[serde(rename = "stock.get")]
    StockGet { sku: String },
    #[serde(rename = "policy.get")]
    PolicyGet { order: String },
    #[serde(rename = "customer.ask")]
    Ask { text: String },
    #[serde(rename = "customer.reply")]
    Reply { text: String },
    #[serde(rename = "returns.open")]
    ReturnOpen { order: String, line: i64, qty: i64, reason: Reason, approval: Option<String> },
    #[serde(rename = "exchanges.open")]
    ExchangeOpen { order: String, line: i64, qty: i64, reason: Reason, new_sku: String, approval: Option<String> },
    #[serde(rename = "orders.reorder")]
    Reorder { order: String, line: i64, qty: i64, approval: Option<String> },
    #[serde(rename = "returns.receive")]
    ReturnReceive { ret: String, condition: Condition },
    #[serde(rename = "shipments.create")]
    Ship { order: String },
    #[serde(rename = "refunds.issue")]
    Refund { ret: String, amount_cents: i64, approval: Option<String> },
    #[serde(rename = "approvals.request")]
    ApprovalRequest { command: Box<Command> },
    #[serde(rename = "approvals.decide")]
    ApprovalDecide { approval: String, grant: bool },
    #[serde(rename = "ticket.escalate")]
    Escalate { reason: String },
    #[serde(rename = "ticket.close")]
    Close { resolution: Resolution },
}

impl Command {
    /// The tool name and arguments as they appear in the log.
    pub fn parts(&self) -> Result<(String, Value), FormatError> {
        let mut value = serde_json::to_value(self)?;
        let args = value["args"].take();
        let tool = value["tool"].as_str().unwrap_or_default().to_owned();
        Ok((tool, args))
    }

    pub fn permits(&self, role: Role) -> bool {
        use Role::{Accounting, Manager, Support, Warehouse};
        let roles: &[Role] = match self {
            Self::OrdersList {}
            | Self::OrdersGet { .. }
            | Self::CatalogSearch { .. }
            | Self::StockGet { .. }
            | Self::PolicyGet { .. } => &[Support, Warehouse, Accounting, Manager],
            Self::Ask { .. }
            | Self::Reply { .. }
            | Self::ReturnOpen { .. }
            | Self::ExchangeOpen { .. }
            | Self::Close { .. } => &[Support, Manager],
            Self::Reorder { .. } => &[Support],
            Self::ReturnReceive { .. } | Self::Ship { .. } => &[Warehouse],
            Self::Refund { .. } => &[Support, Accounting, Manager],
            Self::ApprovalRequest { command } if matches!(**command, Self::Reorder { .. }) => &[Support],
            Self::ApprovalRequest { .. } => &[Support, Accounting],
            Self::ApprovalDecide { .. } => &[Manager],
            Self::Escalate { .. } => &[Support],
        };
        roles.contains(&role)
    }

    pub fn needs_ticket(&self) -> bool {
        matches!(
            self,
            Self::OrdersList {} | Self::Ask { .. } | Self::Reply { .. } | Self::Escalate { .. } | Self::Close { .. }
        )
    }

    /// The digest an approval is bound to: this command with `approval` null.
    pub fn approval_digest(&self) -> Result<String, FormatError> {
        let mut plain = self.clone();
        if let Self::ReturnOpen { approval, .. }
        | Self::ExchangeOpen { approval, .. }
        | Self::Reorder { approval, .. }
        | Self::Refund { approval, .. } = &mut plain
        {
            *approval = None;
        }
        digest(&plain)
    }
}
