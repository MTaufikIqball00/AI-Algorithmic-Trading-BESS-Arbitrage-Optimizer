use crate::models::battery::BatteryConfig;
use crate::models::order::{OrderSide, OrderSubmitRequest, RiskCheckResult};
use std::sync::atomic::{AtomicBool, Ordering};

pub struct RiskManager {
    pub kill_switch_active: AtomicBool,
}

impl Default for RiskManager {
    fn default() -> Self {
        Self {
            kill_switch_active: AtomicBool::new(false),
        }
    }
}

impl RiskManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_kill_switch_active(&self) -> bool {
        self.kill_switch_active.load(Ordering::SeqCst)
    }

    pub fn set_kill_switch(&self, active: bool) {
        self.kill_switch_active.store(active, Ordering::SeqCst);
    }

    pub fn max_charge_headroom_mw(
        config: &BatteryConfig,
        current_soc: f64,
        dt_hours: f64,
    ) -> f64 {
        if config.eta_charge <= 0.0 || dt_hours <= 0.0 {
            return 0.0;
        }
        ((config.soc_max - current_soc).max(0.0) * config.capacity_mwh)
            / (config.eta_charge * dt_hours)
    }

    pub fn max_discharge_headroom_mw(
        config: &BatteryConfig,
        current_soc: f64,
        dt_hours: f64,
    ) -> f64 {
        if dt_hours <= 0.0 {
            return 0.0;
        }
        ((current_soc - config.soc_min).max(0.0) * config.capacity_mwh * config.eta_discharge)
            / dt_hours
    }

    pub fn clamp_power_to_headroom(
        request: &OrderSubmitRequest,
        config: &BatteryConfig,
        current_soc: f64,
        dt_hours: f64,
    ) -> f64 {
        let base_power = request.power_mw.max(0.0).min(config.power_mw);
        match request.side {
            OrderSide::Charge => {
                base_power.min(Self::max_charge_headroom_mw(config, current_soc, dt_hours))
            }
            OrderSide::Discharge => {
                base_power.min(Self::max_discharge_headroom_mw(config, current_soc, dt_hours))
            }
            OrderSide::Idle => 0.0,
        }
    }

    pub fn validate_order(
        &self,
        request: &OrderSubmitRequest,
        config: &BatteryConfig,
        current_soc: f64,
    ) -> RiskCheckResult {
        self.validate_order_with_interval(request, config, current_soc, 1.0, 0.0)
    }

    pub fn validate_order_with_interval(
        &self,
        request: &OrderSubmitRequest,
        config: &BatteryConfig,
        current_soc: f64,
        dt_hours: f64,
        current_active_power_mw: f64,
    ) -> RiskCheckResult {
        let mut reasons = Vec::new();

        // 1. Check Kill-Switch
        if self.is_kill_switch_active() {
            reasons
                .push("Emergency Kill-Switch is ACTIVE. All trading orders rejected.".to_string());
            return RiskCheckResult {
                passed: false,
                reasons,
            };
        }

        // 2. Check Power Rating
        if !request.power_mw.is_finite() || request.power_mw <= 0.0 {
            reasons.push("Order power must be greater than 0 MW.".to_string());
        }

        if request.power_mw > config.power_mw + 1e-3 {
            reasons.push(format!(
                "Requested power {:.1} MW exceeds inverter physical rating of {:.1} MW.",
                request.power_mw, config.power_mw
            ));
        }

        // 3. Check Ramp Rate Limit across interval
        let dt_minutes = (dt_hours * 60.0).max(1.0);
        let signed_req_mw = match request.side {
            OrderSide::Charge => -request.power_mw,
            OrderSide::Discharge => request.power_mw,
            OrderSide::Idle => 0.0,
        };
        if !config.ramp_rate_mw_per_min.is_finite() || config.ramp_rate_mw_per_min <= 0.0 {
            reasons.push("Invalid battery configuration: ramp_rate_mw_per_min must be > 0.".to_string());
        } else {
            let max_ramp_mw = config.ramp_rate_mw_per_min * dt_minutes;
            let delta_mw = (signed_req_mw - current_active_power_mw).abs();
            if delta_mw > max_ramp_mw + 1e-3 {
                reasons.push(format!(
                    "Power transition Δ{:.1} MW (from {:.1} MW to {:.1} MW) exceeds ramp-rate limit of {:.1} MW over {:.0} min.",
                    delta_mw, current_active_power_mw, signed_req_mw, max_ramp_mw, dt_minutes
                ));
            }
        }

        // 4. Check SoC Envelope & Energy Headroom
        match request.side {
            OrderSide::Charge => {
                if current_soc >= config.soc_max - 0.01 {
                    reasons.push(format!(
                        "Battery SoC ({:.1}%) is already at or above maximum operating limit ({:.1}%). Charging prohibited.",
                        current_soc * 100.0,
                        config.soc_max * 100.0
                    ));
                } else {
                    let max_charge_mw = Self::max_charge_headroom_mw(config, current_soc, dt_hours);
                    if request.power_mw > max_charge_mw + 1e-3 {
                        reasons.push(format!(
                            "Requested charge {:.2} MW exceeds available SoC headroom ({:.2} MW max for {:.1}h at {:.1}% SoC).",
                            request.power_mw, max_charge_mw, dt_hours, current_soc * 100.0
                        ));
                    }
                }
            }
            OrderSide::Discharge => {
                if current_soc <= config.soc_min + 0.01 {
                    reasons.push(format!(
                        "Battery SoC ({:.1}%) is already at or below minimum operating reserve ({:.1}%). Discharging prohibited.",
                        current_soc * 100.0,
                        config.soc_min * 100.0
                    ));
                } else {
                    let max_discharge_mw =
                        Self::max_discharge_headroom_mw(config, current_soc, dt_hours);
                    if request.power_mw > max_discharge_mw + 1e-3 {
                        reasons.push(format!(
                            "Requested discharge {:.2} MW exceeds available SoC headroom ({:.2} MW max for {:.1}h at {:.1}% SoC).",
                            request.power_mw, max_discharge_mw, dt_hours, current_soc * 100.0
                        ));
                    }
                }
            }
            OrderSide::Idle => {}
        }

        RiskCheckResult {
            passed: reasons.is_empty(),
            reasons,
        }
    }
}
