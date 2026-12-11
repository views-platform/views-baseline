# ADR-025: One model registry — a model is registered in one list

**Status:** Accepted. Implemented 2026-12-11 (epic #209: #211, #212, #213, #214).
**Date:** 2026-12-11
**Deciders:** Simon
**Consulted:** risk register C-19 and cluster K9 (`reports/technical_risk_register.md`); ADR-012 (model addition protocol), ADR-014 (reproducibility gate), ADR-003 (declarations over inference); epic #209
**Informed:** UFFAC research team

---

## Context

Adding a baseline model to views-baseline means editing several separate places that must agree. In the code:
- the catalog's dispatch dict (`model/catalog.py`, `self.models`);
- a hand-written factory `_get_<name>()` (16 today);
- the config-key table `ReproducibilityGate.Config.ALGORITHM_GENOMES`;
- the package export.

In the tests: two hand-written name sets, plus model lists in the protocol and dual-input tests.

ADR-012 deferred merging them: "Revisit if the catalog grows past ~10 models." The catalog has 16. Since #208 a model missing from a test list fails the suite. That stops silent omission, but a contributor must still find and edit every place.

Simon decided on 2026-12-11 to merge them. Other developers need to be able to add a model without knowing a hidden list of places.

Grounds, from the research library:
- **Ousterhout** (*A Philosophy of Software Design*):
  - the many places show all three symptoms of complexity: change amplification, cognitive load and unknown unknowns [C-839];
  - "which config keys this model needs" written in three modules is information leakage, "one of the most important red flags" [C-849];
  - his remedy is to bring the code for one capability together [C-851].
- **Martin** (*Clean Architecture*):
  - the entries change for one reason at one time, so they belong together (Common Closure Principle) [C-1142];
  - they are true duplication, since every new model changes all of them [C-1178];
  - adding a model should add code, not modify the catalog (OCP) [C-1156];
  - one component, his "Main", may legitimately know every concrete class [C-1169].
- **Fowler** (*Refactoring*): this is *Shotgun Surgery*, a change that "cannot be made at a single clear point" [C-8832].
- **Counterweights**, which shape the design below:
  - Hohpe & Woolf: indirection can make it "impossible to understand which way messages actually flow" [C-6614];
  - Fowler: against speculative flexibility mechanisms [C-8826];
  - ADR-003 and ADR-012's own rejection of auto-discovery.

---

## Decision

**A model is added by declaring its config keys on its class and adding the class to one explicit list. Everything else is derived from that list.**

1. **Keys on the class.** Each catalogued model class declares `CONFIG_KEYS: tuple[str, ...]`, the config keys the config path requires beyond `CORE_GENOME`, in its own class body. A subclass does not inherit it silently: a test requires `"CONFIG_KEYS" in cls.__dict__`. Each key is a constructor parameter of the same name. A key may have a constructor default (e.g. `seed=DEFAULT_SEED`) for direct construction; the config path still requires it (ADR-021).
2. **One explicit list.** `views_baseline/model/registry.py` holds `MODELS`, a plain tuple of the classes in today's `list_models()` order. It derives `GENOMES = {cls.__name__: list(cls.CONFIG_KEYS) for cls in MODELS}`. No decorators, no module scanning, no metaclass: a reader sees every model in one file.
3. **The gate derives from it.** `ReproducibilityGate.Config.ALGORITHM_GENOMES` is `registry.GENOMES`. Each model keeps exactly the same keys, in the same order (`CONFIG_KEYS` copies today's list order), and the type stays `dict[str, list[str]]`. Only the order of the models in the dict changes, to follow the catalog; that is visible only in the "Available:" list of the gate's error message. No code outside this repo reads the dict today (checked 2026-12-11: views-models mentions it only in config comments; its `test_darts_reproducibility.py` reads views-r2darts2's own gate).
4. **One construction.** `BaselineModelCatalog.get_model` builds every model the same way:

   ```python
   cls(targets=self.targets, partition_dict=self.partition_dict, loa=self.loa,
       **{k: self.config[k] for k in cls.CONFIG_KEYS})
   ```

   The dispatch dict and the per-model `_get_*` factories go. `get_model`, `list_models`, their error messages, and `MODEL_GENOMES` (the same object as `ALGORITHM_GENOMES`) stay.
5. **Dependency direction.** `model/catalog.py` stops importing the gate. The catalog and the gate both import `model/registry.py`. Infrastructure depends on the model layer, never the reverse.
6. **Tests read the same list,** with one deliberate exception. One hand-written pin of the model names stays in `tests/test_reproducibility_gate.py`. It is the independent check that the list itself is right, because a guard derived only from what it guards cannot fail (risk register cluster K8).

---

## Rationale

- One place to add a model removes the unknown unknowns for a new contributor (Ousterhout [C-839]). That is the goal of the decision.
- Keeping the keys next to the constructor that takes them puts one design decision in one module [C-849, C-1142].
- The list is explicit rather than discovered. That is the counterweight: the flow stays visible [C-6614], and it follows ADR-003, declarations over inference.
- Every factory already had the same shape (checked 2026-12-11): the universal three arguments plus the genome keys, passed by name. So the single construction function changes no behaviour.

---

## Considered Alternatives

### Auto-discovery (decorator, metaclass, or scanning `model/models/`)

- **Pros:** No list to edit at all.
- **Cons:** It is implicit. Which models exist would be found only by running the code. A module not imported is silently not registered.
- **Reason for rejection:** ADR-003, ADR-012 Alternative A, and the design preference against magic discovery. (One of Alternative A's reasons, that the genome cannot be inferred from the class, no longer holds once `CONFIG_KEYS` is on the class; the others, implicitness and silently unregistered unimported modules, still do.) Hohpe & Woolf's warning about hidden flow [C-6614] applies.

### Keep the separate lists (status quo, with the #208 completeness tests)

- **Pros:** No refactor. Omissions already fail the suite.
- **Cons:** A contributor must still learn and edit four places in the code and keep several test lists in step. The cost falls on exactly the people the repo now needs to welcome.
- **Reason for rejection:** Simon's decision of 2026-12-11; C-839 and C-8832.

### Keep the table in the registry instead of on the class (`{"Name": (Class, keys)}`)

- **Pros:** All keys in one file.
- **Cons:** It separates the keys from the constructor that defines them, which is the leakage this ADR removes [C-849].
- **Reason for rejection:** Ousterhout [C-851], Martin [C-1142].

---

## Consequences

### Positive

- Adding a model means: the class with `CONFIG_KEYS`, its package export, one line in `registry.MODELS`, one name in the pinned test set, a real config in the conformance fixture, and its own tests and docs.
- The catalog loses 16 near-identical factory methods.

### Negative

- Every constructor must keep the uniform shape (`targets`, `partition_dict`, `loa`, plus keys by name). A future model that needs a different construction would need a special case, which nobody needs today.
- The gate now imports the model classes through the registry, so importing the gate imports the models. The catalog already did, and views-models' runtime-smoke job already imports the catalog, so nothing that imports the gate gains a new dependency in practice.

---

## Implementation Notes

Epic #209 carries it out, in five stories:
1. #210: this ADR.
2. #211: `CONFIG_KEYS` on each class.
3. #212: the registry, and the gate and catalog derived from it.
4. #213: the tests read the list.
5. #214: docs and register.

`tests/test_golden.py` must stay byte-identical, and `ALGORITHM_GENOMES` must keep its contents.

---

## Validation & Monitoring

- Tests check:
  - `CONFIG_KEYS` equals each constructor's parameters other than `targets`, `partition_dict` and `loa`, whether defaulted or not;
  - every exported model class is registered;
  - the catalog builds each model with the same arguments the old factories passed.
- `tests/test_falsification_reorg_principles.py::test_ocp_catalog_does_not_hardcode_model_registry` turns from a strict xfail into a normal test. The catalog therefore holds no dict of models at all (that test counts a dict comprehension as hardcoded); `get_model` looks the class up through the registry.

---

## Open Questions

- Should the package exports (`model/models/{point,distributional}/__init__.py`) also be derived? Not now. They are Python's import mechanism and the public API, and a test ties them to the registry.

---

## References

- ADR-002 (topology), ADR-003 (declarations over inference), ADR-012 (model addition protocol), ADR-014 (reproducibility gate), ADR-021 (zero magic, explicit defaults).
- Risk register C-19, cluster K9.
- Library: Ousterhout2018 C-839, C-849, C-851; Martin2017 C-1142, C-1156, C-1169, C-1178; Fowler2018 C-8826, C-8832; HohpeWoolf2003 C-6614.
