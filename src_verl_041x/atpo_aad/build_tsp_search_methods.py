import os
from textwrap import dedent

from task_examples.tsp_construct.evaluator import TSPConstructEvaluator


def _get_tsp_construct_description() -> str:
    return dedent(
        """
        Given a set of nodes with 2D coordinates, construct a Traveling Salesman
        tour that visits each node exactly once and returns to the starting node.

        You must implement a function named `select_next_node`. Do not change this
        function name, because the evaluator will extract and call
        `select_next_node` directly.

        The evaluator solves the problem step by step:
        - It starts from node `0`.
        - At each step it calls `select_next_node(...)`.
        - Your function must choose one node from `unvisited_nodes`.

        Inputs:
        - `current_node`: index of the current node
        - `destination_node`: index of the designated destination node
        - `unvisited_nodes`: NumPy array of currently unvisited node indices
        - `distance_matrix`: full pairwise distance matrix

        Output:
        - The index of the next node to visit

        Goal:
        - Minimize the average tour length across the bundled random instances.
        """
    ).strip()


def _get_tsp_construct_template() -> str:
    return dedent(
        '''
        import numpy as np

        # Do not rename `select_next_node`; the evaluator extracts this exact function name.
        def select_next_node(
            current_node: int,
            destination_node: int,
            unvisited_nodes: np.ndarray,
            distance_matrix: np.ndarray,
        ) -> int:
            """Select the next node in a constructive TSP tour.

            Args:
                current_node: Index of the current node.
                destination_node: Index of the fixed destination node.
                unvisited_nodes: Array of node indices that have not been visited yet.
                distance_matrix: Pairwise Euclidean distance matrix.

            Returns:
                The index of the next node to visit.
            """
            next_node = unvisited_nodes[0]
            return next_node
        '''
    ).strip()


def create_funsearch(omg_config):
    """Build a FunSearch method for the constructive TSP task."""
    from algodisco.methods.funsearch import FunSearch, FunSearchConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = FunSearchConfig(
        task_description=_get_tsp_construct_description(),
        template_program=_get_tsp_construct_template(),
        idea_prompt=True,
        max_samples=30_000,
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
        evaluator=TSPConstructEvaluator(),
        tool_mode=True,
    )


def create_rand_example(omg_config):
    """Build a RandExample search method for the constructive TSP task."""
    from algodisco.methods.rand_example import RandExample, RandExampleConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = RandExampleConfig(
        task_description=_get_tsp_construct_description(),
        template_program=_get_tsp_construct_template(),
        idea_prompt=True,
        max_samples=30_000,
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
        evaluator=TSPConstructEvaluator(),
        tool_mode=True,
    )


def create_one_plus_one_eps(omg_config):
    """Build a (1+1)-EPS search method for the constructive TSP task."""
    from algodisco.methods.one_plus_one_eps import OnePlusOneEPS, OnePlusOneEPSConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = OnePlusOneEPSConfig(
        task_description=_get_tsp_construct_description(),
        template_program=_get_tsp_construct_template(),
        idea_prompt=True,
        max_samples=30_000,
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
        evaluator=TSPConstructEvaluator(),
        tool_mode=True,
    )


def create_eoh(omg_config):
    """Build an EoH search method for the constructive TSP task."""
    from algodisco.methods.eoh import EoHConfig, EoHSearch
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = EoHConfig(
        task_description=_get_tsp_construct_description(),
        template_program=_get_tsp_construct_template(),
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
        evaluator=TSPConstructEvaluator(),
        tool_mode=True,
    )


def create_openevolve(omg_config):
    """Build an OpenEvolve search method for the constructive TSP task."""
    from algodisco.methods.openevolve import OpenEvolve, OpenEvolveConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = OpenEvolveConfig(
        task_description=_get_tsp_construct_description(),
        template_program=_get_tsp_construct_template(),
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
        evaluator=TSPConstructEvaluator(),
        tool_mode=True,
    )
