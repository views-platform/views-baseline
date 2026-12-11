from views_baseline.model.registry import GENOMES, MODELS


class BaselineModelCatalog:
    # The required keys per model, derived from each class's CONFIG_KEYS (ADR-025). The same
    # object as ReproducibilityGate.Config.ALGORITHM_GENOMES.
    MODEL_GENOMES = GENOMES

    def __init__(self, config: dict, partition_dict: dict, loa: str):
        """
        Catalog of available baseline models.

        Reads the views-pipeline-core config vocabulary: ``regression_targets``.
        (``targets`` was a synthesised backward-compatibility key, retired in
        pipeline-core #380; ``combined_targets()`` now *raises* on a config that
        still carries it.) Read once here for every model, so a future rename of the
        platform's target vocabulary is one edit.

        ``classification_targets`` is deliberately not read: no baseline is wired
        for a classification target today, and no baseline config declares one.
        See ADR-012 when that changes — the decision is per-model (Zero/LOCF carry
        over cleanly; the magnitude-fitting families do not), not catalog-wide.
        """
        self.config = config
        self.partition_dict = partition_dict
        self.loa = loa

    @property
    def targets(self) -> list:
        """The target names, read from the one config key that carries them.

        Derived on access rather than stored in ``__init__`` so that
        :meth:`list_models` stays a pure accessor with no config precondition — it is
        declared Stable in ADR-004 and "no side effects" in this class's CIC, and
        enumerating the catalog must not require a config that carries targets.

        Rejects a bare string: ``regression_targets="lr_ged_sb"`` would otherwise
        ``list()`` into nine single-character targets, which both the gate (presence and
        non-emptiness only) and the models accept without complaint.
        """
        raw = self.config["regression_targets"]
        if isinstance(raw, str):
            raise ValueError(
                f"regression_targets must be a sequence of target names, got the string "
                f"{raw!r}. A bare string would be split into one target per character."
            )
        return list(raw)

    def get_model(self, model_name: str):
        """
        Returns an initialized model instance.
        Validates that required config keys for the model are present.

        Every model is built the same way (ADR-025): its class from `model/registry.py`, given
        `targets`, `partition_dict`, `loa` and each of its `CONFIG_KEYS` read from the config.
        """
        cls = next((c for c in MODELS if c.__name__ == model_name), None)
        if cls is None:
            raise ValueError(
                f"Model '{model_name}' is not in the catalog. "
                f"Available: {self.list_models()}"
            )
        missing = [k for k in self.MODEL_GENOMES[model_name] if k not in self.config]
        if missing:
            raise ValueError(
                f"Model '{model_name}' requires config keys {missing} "
                f"but they are missing"
            )
        return cls(
            targets=self.targets, partition_dict=self.partition_dict, loa=self.loa,
            **{k: self.config[k] for k in cls.CONFIG_KEYS},
        )

    def list_models(self):
        return [cls.__name__ for cls in MODELS]
