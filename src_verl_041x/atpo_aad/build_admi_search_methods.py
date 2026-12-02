import os
from textwrap import dedent


def _get_admissible_set_description() -> str:
    return dedent(
        """
        Your task is to design a `priority` function to solve admissible set problem.
        To solve this task, we design a priority function.
        The input of the priority is a valid vector, and the priority function returns the score of the vector.
        After scoring all valid vectors, we will append one with the highest score to the set.
        """
    )


def _get_admissible_set_template() -> str:
    return dedent(
        """
        import math
        import numpy as np

        def priority(el: tuple[int, ...], n: int = 15, w: int = 10) -> float:
            '''Returns the priority with which we want to add `el` to the set.
            Args:
                el: the unique vector has the same number w of non-zero elements.
                n : length of the vector.
                w : number of non-zero elements.
            '''
            return 0.
        """
    ).strip()


def create_sampling():
    """Hard-code a minimal runnable random search method for now."""
    from task_examples.admissible_set.evaluator import AdmissibleSetEvaluator
    from algodisco.methods.randsample import RandSample, RandSampleConfig
    from algodisco.providers.logger.pickle_logger import BasePickleLogger

    config = RandSampleConfig(
        task_description=_get_admissible_set_description(),
        template_program=_get_admissible_set_template(),
        idea_prompt=True,
        max_samples=50_000,
    )
    logger = BasePickleLogger(
        logdir=os.environ["SEARCH_LOG_DIR"]
    )
    return RandSample(
        config=config,
        logger=logger,
        evaluator=AdmissibleSetEvaluator(),
        tool_mode=True,
    )


def create_funsearch(omg_config):
    """Hard-code a minimal runnable random search method for now."""
    from task_examples.admissible_set.evaluator import AdmissibleSetEvaluator
    from algodisco.methods.funsearch import FunSearch, FunSearchConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = FunSearchConfig(
        task_description=_get_admissible_set_description(),
        template_program=_get_admissible_set_template(),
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
        evaluator=AdmissibleSetEvaluator(),
        tool_mode=True,
    )


def create_rand_example(omg_config):
    """Build a RandExample search method for the admissible-set task."""
    from task_examples.admissible_set.evaluator import AdmissibleSetEvaluator
    from algodisco.methods.rand_example import RandExample, RandExampleConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = RandExampleConfig(
        task_description=_get_admissible_set_description(),
        template_program=_get_admissible_set_template(),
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
        evaluator=AdmissibleSetEvaluator(),
        tool_mode=True,
    )


def create_one_plus_one_eps(omg_config):
    """Build a (1+1)-EPS search method for the admissible-set task."""
    from task_examples.admissible_set.evaluator import AdmissibleSetEvaluator
    from algodisco.methods.one_plus_one_eps import OnePlusOneEPS, OnePlusOneEPSConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = OnePlusOneEPSConfig(
        task_description=_get_admissible_set_description(),
        template_program=_get_admissible_set_template(),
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
        evaluator=AdmissibleSetEvaluator(),
        tool_mode=True,
    )


def create_eoh(omg_config):
    """Build an EoH search method for the admissible-set task."""
    from task_examples.admissible_set.evaluator import AdmissibleSetEvaluator
    from algodisco.methods.eoh import EoHConfig, EoHSearch
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = EoHConfig(
        task_description=_get_admissible_set_description(),
        template_program=_get_admissible_set_template(),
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
        evaluator=AdmissibleSetEvaluator(),
        tool_mode=True,
    )


def create_openevolve(omg_config):
    """Build an OpenEvolve search method for the admissible-set task."""
    from task_examples.admissible_set.evaluator import AdmissibleSetEvaluator
    from algodisco.methods.openevolve import OpenEvolve, OpenEvolveConfig
    from algodisco.providers.logger.swanlab_logger import BaseSwanLabLogger

    config = OpenEvolveConfig(
        task_description=_get_admissible_set_description(),
        template_program=_get_admissible_set_template(),
        max_samples=20_000,
        idea_prompt=True,
        num_evaluators=32,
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
        evaluator=AdmissibleSetEvaluator(),
        tool_mode=True,
    )
