"""Paths and project-wide constants."""

from pathlib import Path

ROOT      = Path(__file__).resolve().parent.parent
RAW       = ROOT / "data" / "raw"
INTERIM   = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
REPORTS   = ROOT / "reports"

# Which category to build on. "HOBBIES" while iterating; None = everything.
SCOPE = None

N_DAYS = 1941

# Reconciliation target: total units in sales_train_evaluation.csv,
# measured in Phase 0. If a melt ever disagrees with this, the melt is wrong.
TOTAL_UNITS_ALL = 66_927_173

# ---- time split. M5 standard: the last 28 days are the competition test
# window, so a MASE here is directly comparable to 5,558 published scores.
TRAIN_END = 1885     # 2011-01-29 -> 2016-03-27
VALID_END = 1913     # 2016-03-28 -> 2016-04-24
TEST_END  = 1941     # 2016-04-25 -> 2016-05-22

# Syntetos-Boylan-Croston (2005) cutoffs. Derived for weekly/monthly data —
# on daily data expect most series to land lumpy. That is a result, not a bug.
ADI_CUT = 1.32
CV2_CUT = 0.49

# A series with fewer in-life training days than this is not classified.
MIN_TRAIN_DAYS = 60

# ---- forecast horizons
# Day 1914 is Monday 25 Apr 2016. Planners sit down Monday, stock ships
# Tuesday and has to last until the next delivery — so the DECISION horizon
# is one week. The 28-day window exists for comparability with published
# M5 scores, not because anyone decides four weeks ahead.
H_DECISION = 7
H_COMPARE = 28
ORIGIN = TRAIN_END + 1        # day 1886, first day forecast from
TEST_ORIGIN = VALID_END + 1   # day 1914, Monday 25 Apr 2016

# A feature must reach back at least as far as the horizon is long, or at
# the far end of the horizon it reads days that have not happened yet.
#   28 -> legal for the 28-day M5 comparability window
#    8 -> legal for the 7-day decision window, and much fresher
# The two are different experiments and must not share a features file.
SAFE_SHIFT = 8



# M5 gives selling price only, never cost. Margin is therefore an ASSUMED
# parameter, swept per category rather than guessed once. Every cost result
# gets reported as a range across this grid, never as a single number.
MARGIN_SWEEP = {
    "FOODS":     [0.15, 0.20, 0.25, 0.30],   # grocery, thin margins
    "HOUSEHOLD": [0.25, 0.30, 0.35, 0.40],
    "HOBBIES":   [0.35, 0.40, 0.45, 0.50],   # discretionary, fatter
}

# ---- newsvendor cost parameters. All assumed, all swept.

# Goodwill: a stockout costs the lost margin, plus some multiple of it for
# the customer who goes elsewhere. 0.0 = lost margin only (conservative).
GOODWILL_SWEEP = [0.0, 0.5, 1.0]

CAPITAL_RATE = [0.08, 0.12]        # annual cost of capital

# What happens to a unit of excess. FOODS is largely perishable and gets
# written off; HOBBIES and HOUSEHOLD get marked down and mostly clear.
EXCESS = {
    "FOODS": dict(sell_through=[0.00, 0.10, 0.20],
                  markdown=[0.30],
                  years_held=[0.04]),          # ~2 weeks, then binned
    "HOBBIES": dict(sell_through=[0.50, 0.70, 0.90],
                    markdown=[0.30, 0.50, 0.70],
                    years_held=[0.25, 0.50, 1.00]),
    "HOUSEHOLD": dict(sell_through=[0.50, 0.70, 0.90],
                      markdown=[0.30, 0.50, 0.70],
                      years_held=[0.25, 0.50, 1.00]),
}

CATEGORIES = ["FOODS", "HOBBIES", "HOUSEHOLD"]

def in_scope(scope=SCOPE):
    """Categories covered by the current SCOPE. None means all of them."""
    return [scope] if scope else CATEGORIES

# Service levels to train targets at. The critical ratio of every in-scope
# category is added to this at runtime, so each category can be ordered at
# its own ratio while the sweep stays comparable across them.
ALPHA_GRID = [0.50, 0.60, 0.75, 0.85, 0.90, 0.95]

# ---- Level 3: DC excess deployment
# Cover the DC aims to hold, by category. One threshold for all three would
# flag the entire slow-moving range as excess and miss the real overhang in
# food. FOODS is perishable; discretionary lines with long supplier lead
# times genuinely carry a quarter.
DC_COVER_WEEKS = {"FOODS": 2, "HOUSEHOLD": 13, "HOBBIES": 13}
DC_COVER_SWEEP = [0.5, 1.0, 2.0]        # multiplier on the above

# The opening DC position is what a buyer committed months ago, against
# LAST YEAR's demand for the same weeks. Items whose demand has since
# collapsed become the overhang; items that grew run short. Both arise from
# real data rather than being injected.
BUY_MULTIPLE = [1.0, 1.5, 2.0]

STORE_CAP_WEEKS = 13        # no store gets more than a quarter's own cover
SHIP_FLOOR = 5              # below this many units, markdown beats a van

# ---- Level 4: DC purchasing
# 52 weeks, so a purchasing policy is tested over 13 review cycles rather
# than two. Demand here is a trailing average of what stores actually
# pulled — NOT the ML forecast, which was trained on part of this window
# and would be predicting days it had memorised.
BUY_START = TEST_END - 364           # day 1578 — scoring starts here
BUY_WARM = 182                       # 26 weeks of warm-up before it
BUY_REVIEW = 28                      # place orders every 4 weeks
# Lead times and policy, split by category. A policy split with no
# lead-time split would be arbitrary.
SUPPLY = {
    "FOODS":     dict(lead=[7, 14, 28],    policy="sS"),        # domestic, fast
    "HOUSEHOLD": dict(lead=[28, 56, 84],   policy="sS"),
    "HOBBIES":   dict(lead=[84, 140, 182], policy="seasonal"),  # imported
}

ORDER_MULTIPLE = [1, 12, 48]         # case pack / pallet sizes, swept
SAFETY_Z = [0.0, 1.0, 1.64, 2.33, 3.00, 4.0, 5.0]   # widened: 1.64 was at the edge