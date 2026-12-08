"""luckcheck: did your backtest beat random portfolios, or just get lucky?"""
from .core import METRICS, LuckResult, luck_check, random_portfolio_returns

__all__ = ["METRICS", "LuckResult", "luck_check", "random_portfolio_returns"]
__version__ = "0.1.0"
