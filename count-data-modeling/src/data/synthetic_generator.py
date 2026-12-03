"""Synthetic hospitality count data with exposure, overdispersion, zeros and censoring.

Each row carries ``observed_date``: the day its count becomes known. Feature
engineering uses only rows observed before a forecast's ``as_of_date``.
``latent_demand`` and ``is_sold_out`` are outcomes and are never model inputs.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import DAYS_TO_ARRIVAL, LEAD_BUCKETS, MEAL_PERIODS, SEGMENTS


def _calendar(cfg: dict[str, Any]) -> pd.DatetimeIndex:
    return pd.date_range(cfg["data"]["start_date"], periods=cfg["data"]["n_days"], freq="D")


def _day_effects(rng: np.random.Generator, dates: pd.DatetimeIndex, n_entities: int) -> dict[str, np.ndarray]:
    """Shared (entity, day) drivers: weather, events and unobserved shocks."""
    shape = (n_entities, len(dates))
    doy = dates.dayofyear.to_numpy()
    rain_prob = 0.28 + 0.15 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    precip = np.where(rng.random(shape) < rain_prob, rng.gamma(1.4, 6.0, shape), 0.0)
    forecast = np.clip(precip * rng.lognormal(0.0, 0.35, shape) + rng.normal(0, 0.4, shape), 0, None)
    forecast[forecast < 0.5] = 0.0
    event = (rng.random(shape) < 0.07).astype(int)
    convention = np.where(rng.random(shape) < 0.025, rng.uniform(0.3, 0.9, shape), 0.0)
    weather_shock = np.where(rng.random(shape) < 0.04, rng.normal(0, 0.55, shape), 0.0)
    return {
        "precip": precip, "forecast": forecast.round(2), "event": event,
        "convention": convention, "weather_shock": weather_shock,
    }


def _season(dates: pd.DatetimeIndex) -> np.ndarray:
    doy = dates.dayofyear.to_numpy()
    return 0.22 * np.sin(2 * np.pi * (doy - 100) / 365.25) + 0.08 * np.cos(4 * np.pi * doy / 365.25)


def _nb_draw(rng: np.random.Generator, mu: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Gamma-Poisson draw so that Var(Y) = mu + alpha * mu^2."""
    return rng.poisson(rng.gamma(1.0 / alpha, mu * alpha))


def generate_room_bookings(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Room pickup at grain (property, stay date, days to arrival, segment)."""
    dates = _calendar(cfg)
    n_prop, n_days = cfg["data"]["n_properties"], len(dates)
    eff = _day_effects(rng, dates, n_prop)
    grid = np.meshgrid(np.arange(n_prop), np.arange(n_days), np.arange(len(DAYS_TO_ARRIVAL)),
                       np.arange(len(SEGMENTS)), indexing="ij")
    p, d, k, s = (g.ravel() for g in grid)
    n = p.size
    dta = np.array(DAYS_TO_ARRIVAL)[k]
    dow = dates.dayofweek.to_numpy()[d]

    inventory = np.array([180, 260, 340])[p % 3]
    day_available = rng.uniform(0.45, 1.0, (n_prop, n_days))
    available = np.maximum(np.round(inventory * day_available[p, d] * rng.uniform(0.9, 1.1, n)), 20)
    rate_ratio = np.clip(rng.normal(1.0, 0.09, n) + 0.05 * eff["event"][p, d], 0.7, 1.35)

    seg_base = np.array([0.036, 0.024, 0.014])[s]
    lead_curve = np.exp(-dta / 18.0) * 0.85 + 0.15
    dow_effect = np.where(
        s == 1,
        np.array([0.25, 0.35, 0.30, 0.15, -0.20, -0.55, -0.30])[dow],
        np.array([-0.15, -0.20, -0.10, 0.05, 0.35, 0.40, -0.05])[dow],
    )
    elasticity = np.array([-1.8, -0.8, -0.5])[s]
    log_rate = (
        np.log(seg_base) + np.log(lead_curve) + dow_effect + _season(dates)[d]
        + elasticity * np.log(rate_ratio) + 0.35 * eff["event"][p, d]
        - 0.008 * np.minimum(eff["forecast"][p, d], 30) * (dta <= 3)
        + eff["convention"][p, d] * np.where(s == 2, 1.2, 0.6)
        + np.array([0.0, 0.08, -0.07])[p % 3]
    )
    mu = available * np.exp(log_rate)
    latent = _nb_draw(rng, mu, np.array([0.15, 0.22, 0.65])[s])
    zero_prob = np.where(s == 2, 0.15 + 0.45 * (dta >= 14), 0.02 + 0.08 * (dta >= 30))
    latent = np.where(rng.random(n) < zero_prob, 0, latent)

    # Capacity censoring: each segment/lead cell can sell at most its allotment.
    peak = np.isin(dow, [4, 5]) | (eff["event"][p, d] == 1) | (eff["convention"][p, d] > 0)
    allotment = np.ceil(available * np.where(peak, 0.07, 0.14)).astype(int)
    observed = np.minimum(latent, allotment)

    return pd.DataFrame({
        "property_id": np.char.add("PROP_", (p + 1).astype(str)),
        "stay_date": dates[d],
        "days_to_arrival": dta,
        "market_segment": np.array(SEGMENTS)[s],
        "available_rooms": available.astype(int),
        "rate_ratio": rate_ratio.round(3),
        "weather_precip": eff["forecast"][p, d],
        "is_event": eff["event"][p, d],
        "bookings": observed.astype(int),
        "latent_demand": latent.astype(int),
        "is_sold_out": (latent > allotment).astype(int),
        "observed_date": dates[d] - pd.to_timedelta(dta, unit="D"),
    })


def generate_walkin_covers(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Walk-in covers at grain (outlet, service date, meal period)."""
    dates = _calendar(cfg)
    n_out, n_days = cfg["data"]["n_outlets"], len(dates)
    eff = _day_effects(rng, dates, n_out)
    grid = np.meshgrid(np.arange(n_out), np.arange(n_days), np.arange(len(MEAL_PERIODS)), indexing="ij")
    o, d, m = (g.ravel() for g in grid)
    n = o.size
    dow = dates.dayofweek.to_numpy()[d]

    hours = np.array([3.5, 3.0, 5.0])[m]
    seats = np.array([40, 60, 80, 55, 70, 90])[o % 6]
    turns = (seats * rng.uniform(0.28, 0.40, n)).round(2)  # table turns per operating hour
    exposure = (hours * turns).round(2)
    rate_ratio = np.clip(rng.normal(1.0, 0.07, n), 0.75, 1.3)
    outdoor = (o % 2 == 0).astype(float)
    weekend = np.array([-0.18, -0.15, -0.08, 0.0, 0.28, 0.45, 0.20])[dow]

    log_rate = (
        np.log(np.array([0.42, 0.38, 0.55])[m]) + weekend * np.where(m == 0, 0.5, 1.0)
        + 0.6 * _season(dates)[d] - 0.9 * np.log(rate_ratio)
        - (0.012 + 0.018 * outdoor) * np.minimum(eff["precip"][o, d], 30)
        + eff["weather_shock"][o, d] + 0.30 * eff["event"][o, d] + 0.8 * eff["convention"][o, d]
        + np.array([0.0, 0.12, -0.1, 0.05, -0.05, 0.1])[o % 6]
    )
    covers = _nb_draw(rng, exposure * np.exp(log_rate), np.array([0.10, 0.20, 0.16])[m])

    return pd.DataFrame({
        "outlet_id": np.char.add("OUTLET_", (o + 1).astype(str)),
        "service_date": dates[d],
        "meal_period": np.array(MEAL_PERIODS)[m],
        "operating_hours": hours,
        "table_turns": turns,
        "seat_turn_capacity": exposure,
        "rate_ratio": rate_ratio.round(3),
        "weather_precip": eff["forecast"][o, d],
        "is_event": eff["event"][o, d],
        "covers": covers.astype(int),
        "latent_demand": covers.astype(int),
        "is_sold_out": np.zeros(n, dtype=int),
        "observed_date": dates[d],
    })


def generate_group_cancellations(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Group cancellations at grain (property, stay date, lead-time bucket)."""
    dates = _calendar(cfg)
    n_prop, n_days = cfg["data"]["n_properties"], len(dates)
    eff = _day_effects(rng, dates, n_prop)
    buckets = list(LEAD_BUCKETS)
    grid = np.meshgrid(np.arange(n_prop), np.arange(n_days), np.arange(len(buckets)), indexing="ij")
    p, d, b = (g.ravel() for g in grid)
    n = p.size
    dow = dates.dayofweek.to_numpy()[d]

    on_books = np.maximum(
        np.round(rng.gamma(6.0, 8.0, n) * np.array([1.0, 1.3, 1.6])[p % 3] * (1 + eff["convention"][p, d])), 5
    ).astype(int)
    rate_ratio = np.clip(rng.normal(1.0, 0.08, n), 0.75, 1.3)
    log_rate = (
        np.log(np.array([0.045, 0.065, 0.055, 0.035])[b]) + 1.4 * np.log(rate_ratio)
        + 0.015 * np.minimum(eff["forecast"][p, d], 30) * (b == 0)
        - 0.25 * eff["event"][p, d] - _season(dates)[d] + np.where(np.isin(dow, [0, 6]), 0.15, 0.0)
    )
    counts = _nb_draw(rng, on_books * np.exp(log_rate), np.full(n, 0.7))
    block = rng.random(n) < 0.03  # a whole block walks away
    counts = counts + np.where(block, rng.binomial(on_books, rng.uniform(0.15, 0.5, n)), 0)
    logit_zero = 0.55 + np.array([-0.4, -0.1, 0.2, 0.6])[b] - 0.012 * (on_books - 60) + 2.0 * (rate_ratio < 0.92)
    zero = rng.random(n) < 1.0 / (1.0 + np.exp(-logit_zero))
    counts = np.minimum(np.where(zero & ~block, 0, counts), on_books)

    return pd.DataFrame({
        "property_id": np.char.add("PROP_", (p + 1).astype(str)),
        "stay_date": dates[d],
        "lead_time_bucket": np.array(buckets)[b],
        "rooms_on_books": on_books,
        "rate_ratio": rate_ratio.round(3),
        "weather_precip": eff["forecast"][p, d],
        "is_event": eff["event"][p, d],
        "cancellations": counts.astype(int),
        "latent_demand": counts.astype(int),
        "is_sold_out": np.zeros(n, dtype=int),
        "observed_date": dates[d],
    })


def generate_all(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Generate all three datasets deterministically from ``cfg['seed']``."""
    generators = {
        "room_bookings": generate_room_bookings,
        "walkin_covers": generate_walkin_covers,
        "group_cancellations": generate_group_cancellations,
    }
    return {
        name: gen(cfg, np.random.default_rng([cfg["seed"], idx]))
        for idx, (name, gen) in enumerate(generators.items())
    }
