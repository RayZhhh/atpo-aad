import os
from textwrap import dedent

from task_examples.online_bin_packing.evaluator import OnlineBinPackingEvaluator


def _get_online_bin_packing_description() -> str:
    return dedent(
        """
        Online bin packing receives items one by one and must place each item
        immediately, without revisiting earlier decisions.

        You must implement a function named `priority`. Do not change this function
        name, because the evaluator will extract and call `priority` directly.

        Design this `priority` function so it scores every currently valid bin for
        the incoming item. The evaluator assigns the item to the valid bin with the
        highest priority score.

        Inputs:
        - `item`: the size of the arriving item.
        - `bins`: a NumPy array containing the remaining capacities of all bins that
          can still fit the item.

        Output:
        - A NumPy array of priority scores with the same shape as `bins`.

        Goal:
        - Minimize the total number of bins used across the evaluation dataset.
        """
    ).strip()


def _get_online_bin_packing_template() -> str:
    return dedent(
        '''
        import numpy as np

        # Do not rename `priority`; the evaluator extracts this exact function name.
        def priority(item: float, bins: np.ndarray) -> np.ndarray:
            """Return a priority score for each currently valid bin.

            Args:
                item: Size of the arriving item.
                bins: Remaining capacities of the bins that can still fit the item.

            Returns:
                One score per valid bin. Larger values mean the bin is preferred.
            """
            return -(bins - item)
        '''
    ).strip()


def create_funsearch(omg_config):
    """Build a FunSearch method for the online bin packing task."""
    from algodisco.methods.funsearch import FunSearch, FunSearchConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = FunSearchConfig(
        task_description=_get_online_bin_packing_description(),
        template_program=_get_online_bin_packing_template(),
        idea_prompt=True,
        max_samples=20_000,
    )
    logger = BaseSwanLabLogger(
        logdir=os.environ["SEARCH_LOG_DIR"],
        project=os.environ.get("SWANLAB_PROJ_NAME", "ATPO-AAD"),
        experiment_name=os.environ.get(
            "SWANLAB_EXP_NAME",
            f"{omg_config.search_config.task}_{omg_config.search_config.method}",
        ),
        swanlab_logdir=os.environ.get("SWANLAB_LOG_DIR"),
        api_key=os.environ.get("SWANLAB_API_KEY"),
        lazy_init=True,
    )
    return FunSearch(
        config=config,
        logger=logger,
        evaluator=OnlineBinPackingEvaluator(),
        tool_mode=True,
    )


def create_rand_example(omg_config):
    """Build a RandExample search method for the online bin packing task."""
    from algodisco.methods.rand_example import RandExample, RandExampleConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = RandExampleConfig(
        task_description=_get_online_bin_packing_description(),
        template_program=_get_online_bin_packing_template(),
        idea_prompt=True,
        max_samples=20_000,
    )
    logger = BaseSwanLabLogger(
        logdir=os.environ["SEARCH_LOG_DIR"],
        project=os.environ.get("SWANLAB_PROJ_NAME", "ATPO-AAD"),
        experiment_name=os.environ.get(
            "SWANLAB_EXP_NAME",
            f"{omg_config.search_config.task}_{omg_config.search_config.method}",
        ),
        swanlab_logdir=os.environ.get("SWANLAB_LOG_DIR"),
        api_key=os.environ.get("SWANLAB_API_KEY"),
        lazy_init=True,
    )
    return RandExample(
        config=config,
        logger=logger,
        evaluator=OnlineBinPackingEvaluator(),
        tool_mode=True,
    )


def create_one_plus_one_eps(omg_config):
    """Build a (1+1)-EPS search method for the online bin packing task."""
    from algodisco.methods.one_plus_one_eps import OnePlusOneEPS, OnePlusOneEPSConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = OnePlusOneEPSConfig(
        task_description=_get_online_bin_packing_description(),
        template_program=_get_online_bin_packing_template(),
        idea_prompt=True,
        max_samples=20_000,
    )
    logger = BaseSwanLabLogger(
        logdir=os.environ["SEARCH_LOG_DIR"],
        project=os.environ.get("SWANLAB_PROJ_NAME", "ATPO-AAD"),
        experiment_name=os.environ.get(
            "SWANLAB_EXP_NAME",
            f"{omg_config.search_config.task}_{omg_config.search_config.method}",
        ),
        swanlab_logdir=os.environ.get("SWANLAB_LOG_DIR"),
        api_key=os.environ.get("SWANLAB_API_KEY"),
        lazy_init=True,
    )
    return OnePlusOneEPS(
        config=config,
        logger=logger,
        evaluator=OnlineBinPackingEvaluator(),
        tool_mode=True,
    )


def create_eoh(omg_config):
    """Build an EoH search method for the online bin packing task."""
    from algodisco.methods.eoh import EoHConfig, EoHSearch
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = EoHConfig(
        task_description=_get_online_bin_packing_description(),
        template_program=_get_online_bin_packing_template(),
        max_samples=20_000,
    )
    logger = BaseSwanLabLogger(
        logdir=os.environ["SEARCH_LOG_DIR"],
        project=os.environ.get("SWANLAB_PROJ_NAME", "ATPO-AAD"),
        experiment_name=os.environ.get(
            "SWANLAB_EXP_NAME",
            f"{omg_config.search_config.task}_{omg_config.search_config.method}",
        ),
        swanlab_logdir=os.environ.get("SWANLAB_LOG_DIR"),
        api_key=os.environ.get("SWANLAB_API_KEY"),
        lazy_init=True,
    )
    return EoHSearch(
        config=config,
        logger=logger,
        evaluator=OnlineBinPackingEvaluator(),
        tool_mode=True,
    )


def create_openevolve(omg_config):
    """Build an OpenEvolve search method for the online bin packing task."""
    from algodisco.methods.openevolve import OpenEvolve, OpenEvolveConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = OpenEvolveConfig(
        task_description=_get_online_bin_packing_description(),
        template_program=_get_online_bin_packing_template(),
        max_samples=20_000,
        idea_prompt=True,
    )
    logger = BaseSwanLabLogger(
        logdir=os.environ["SEARCH_LOG_DIR"],
        project=os.environ.get("SWANLAB_PROJ_NAME", "ATPO-AAD"),
        experiment_name=os.environ.get(
            "SWANLAB_EXP_NAME",
            f"{omg_config.search_config.task}_{omg_config.search_config.method}",
        ),
        swanlab_logdir=os.environ.get("SWANLAB_LOG_DIR"),
        api_key=os.environ.get("SWANLAB_API_KEY"),
        lazy_init=True,
    )
    return OpenEvolve(
        config=config,
        logger=logger,
        evaluator=OnlineBinPackingEvaluator(),
        tool_mode=True,
    )
