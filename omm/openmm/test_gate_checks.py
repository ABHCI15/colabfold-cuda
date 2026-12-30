#!/usr/bin/env python3
"""Pure-CPU regression tests for omm/openmm/test_parity.py and omm/openmm/test_integrator.py.

Executes the actual test scripts with lightweight OpenMM / omm_openmm / systems stubs so
false-PASS regressions are verified against the production gate predicates directly.
"""
import contextlib
import copy
import io
import os
import runpy
import sys
import types
import unittest
from unittest import mock

import numpy as np

OPENMM_DIR = os.path.dirname(os.path.abspath(__file__))
PARITY_SCRIPT = os.path.join(OPENMM_DIR, "test_parity.py")
INTEGRATOR_SCRIPT = os.path.join(OPENMM_DIR, "test_integrator.py")


class FakeQuantity:
    def __init__(self, val):
        self.val = val

    def value_in_unit(self, _unit):
        return copy.deepcopy(self.val)

    def _raw(self, other):
        return other.val if isinstance(other, FakeQuantity) else other

    def __mul__(self, other):
        return FakeQuantity(self.val * self._raw(other))

    def __rmul__(self, other):
        return FakeQuantity(self._raw(other) * self.val)

    def __truediv__(self, other):
        return FakeQuantity(self.val / self._raw(other))

    def __rtruediv__(self, other):
        return FakeQuantity(self._raw(other) / self.val)

    def __add__(self, other):
        return FakeQuantity(self.val + self._raw(other))

    def __sub__(self, other):
        return FakeQuantity(self.val - self._raw(other))

    def __pow__(self, other):
        return FakeQuantity(self.val ** self._raw(other))

    def __getitem__(self, item):
        return FakeQuantity(self.val[item])


class FakeVec3:
    def __init__(self, x, y, z):
        self._v = np.array([float(x), float(y), float(z)], dtype=float)

    def __mul__(self, other):
        if isinstance(other, FakeQuantity):
            return FakeQuantity(self._v * other.val)
        return FakeVec3(*(self._v * float(other)))

    def __rmul__(self, other):
        return self.__mul__(other)

    def __getitem__(self, idx):
        return FakeQuantity(float(self._v[idx]))

    def value_in_unit(self, _unit):
        return self._v.copy()


class FakeUnitModule(types.ModuleType):
    def __init__(self):
        super().__init__("openmm.unit")
        self.nanometer = FakeQuantity(1.0)
        self.kilojoule_per_mole = FakeQuantity(1.0)
        self.kelvin = FakeQuantity(1.0)
        self.picosecond = FakeQuantity(1.0)
        self.bar = FakeQuantity(1.0)
        self.dalton = FakeQuantity(1.0)
        self.radian = FakeQuantity(1.0)
        self.MOLAR_GAS_CONSTANT_R = FakeQuantity(0.00831446261815324)


def _make_base_env(
    *,
    num_atoms=12,
    state_hook=None,
    barostat_hook=None,
    native_loop_fn=None,
    vsites_idx=(),
    extra_baro_energy_scale=0.0,
):
    """Build minimal fake openmm, openmm.app, openmm.unit, systems, and omm_openmm modules."""
    mm = types.ModuleType("openmm")
    unit = FakeUnitModule()
    app = types.ModuleType("openmm.app")
    mm.unit = unit
    mm.app = app
    mm.Vec3 = FakeVec3

    class OpenMMException(Exception):
        pass

    mm.OpenMMException = OpenMMException

    class _BaseForce:
        def __init__(self, *args, **kwargs):
            self._group = 0
            self._freq = 25

        def setForceGroup(self, g):
            self._group = g

        def setFrequency(self, f):
            self._freq = f

        def setRandomNumberSeed(self, s):
            self._seed = s

        def setUsesPeriodicBoundaryConditions(self, flag):
            self._pbc = flag

        def setUseLongRangeCorrection(self, flag):
            self._lrc = flag

        def setUseSwitchingFunction(self, flag):
            self._sw = flag

        def setSwitchingDistance(self, d):
            self._swd = d

        def setNonbondedMethod(self, m):
            self._method = m

        def setCutoffDistance(self, d):
            self._cut = d

        def addGlobalParameter(self, name, val):
            pass

        def addPerParticleParameter(self, name):
            pass

        def addPerBondParameter(self, name):
            pass

        def addPerAngleParameter(self, name):
            pass

        def addPerTorsionParameter(self, name):
            pass

        def addParticle(self, *args):
            pass

        def addExclusion(self, *args):
            pass

        def addInteractionGroup(self, g1, g2):
            self._igroups = getattr(self, "_igroups", [])
            self._igroups.append((list(g1), list(g2)))

        def getNumInteractionGroups(self):
            return len(getattr(self, "_igroups", []))

        def getInteractionGroupParameters(self, idx):
            return self._igroups[idx]

        def addTabulatedFunction(self, name, fn):
            self._tabs = getattr(self, "_tabs", [])
            self._tabs.append(fn)

        def getTabulatedFunction(self, idx):
            return self._tabs[idx]

        def addComputedValue(self, name, expr):
            pass

        def updateParametersInContext(self, ctx):
            pass

    class NonbondedForce(_BaseForce):
        PME = 1
        CutoffPeriodic = 2
        NoCutoff = 3
        CutoffNonPeriodic = 4
        LJPME = 5
        Ewald = 6

        def __init__(self):
            super().__init__()
            self._method = self.PME
            self._cut = FakeQuantity(0.9)
            self._particles = [(0.1, 0.3, 0.5) for _ in range(num_atoms)]
            self._exceptions = [(0, 1, 0.0, 0.3, 0.0)]

        def getNonbondedMethod(self):
            return self._method

        def getCutoffDistance(self):
            return self._cut

        def setEwaldErrorTolerance(self, tol):
            self._tol = tol

        def setPMEParameters(self, *args):
            pass

        def setLJPMEParameters(self, *args):
            pass

        def setReactionFieldDielectric(self, eps):
            pass

        def setUseDispersionCorrection(self, flag):
            pass

        def setExceptionsUsePeriodicBoundaryConditions(self, flag):
            pass

        def setReciprocalSpaceForceGroup(self, g):
            pass

        def setIncludeDirectSpace(self, flag):
            pass

        def getNumParticles(self):
            return len(self._particles)

        def getParticleParameters(self, i):
            q, sg, ep = self._particles[i]
            return (FakeQuantity(q), FakeQuantity(sg), FakeQuantity(ep))

        def setParticleParameters(self, i, q, sg, ep):
            self._particles[i] = (q, sg, ep)

        def addParticle(self, q, sg, ep):
            self._particles.append((q, sg, ep))

        def addParticleParameterOffset(self, *args):
            pass

        def getNumExceptions(self):
            return len(self._exceptions)

        def getExceptionParameters(self, k):
            return self._exceptions[k]

        def setExceptionParameters(self, k, *args):
            self._exceptions[k] = args

        def addException(self, *args):
            self._exceptions.append(args)

        def addExceptionParameterOffset(self, *args):
            pass

    class HarmonicBondForce(_BaseForce):
        def __init__(self):
            super().__init__()
            self._bonds = [(0, 1, FakeQuantity(0.15), FakeQuantity(1000.0))] * 6

        def getNumBonds(self):
            return len(self._bonds)

        def getBondParameters(self, k):
            return self._bonds[k % len(self._bonds)]

        def addBond(self, *args):
            self._bonds.append(args)

    class HarmonicAngleForce(_BaseForce):
        def __init__(self):
            super().__init__()
            self._angles = [(0, 1, 2, FakeQuantity(1.9), FakeQuantity(100.0))] * 6

        def getNumAngles(self):
            return len(self._angles)

        def getAngleParameters(self, k):
            return self._angles[k % len(self._angles)]

        def addAngle(self, *args):
            self._angles.append(args)

    class PeriodicTorsionForce(_BaseForce):
        def __init__(self):
            super().__init__()
            self._tors = [(0, 1, 2, 3, 1, FakeQuantity(0.0), FakeQuantity(5.0))] * 100

        def getNumTorsions(self):
            return len(self._tors)

        def getTorsionParameters(self, k):
            return self._tors[k % len(self._tors)]

        def addTorsion(self, *args):
            self._tors.append(args)

    class CMMotionRemover(_BaseForce):
        pass

    class MonteCarloBarostat(_BaseForce):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._seed = None

        def setRandomNumberSeed(self, s):
            self._seed = s

    class MonteCarloAnisotropicBarostat(_BaseForce):
        pass

    class MonteCarloMembraneBarostat(_BaseForce):
        XYIsotropic = 0
        XYAnisotropic = 1
        ZFree = 0
        ZFixed = 1
        ConstantVolume = 2

    class MonteCarloFlexibleBarostat(_BaseForce):
        pass

    class CustomExternalForce(_BaseForce):
        def __init__(self, expr):
            super().__init__()
            self._parts = []

        def addParticle(self, idx, params):
            self._parts.append((idx, params))

        def getNumParticles(self):
            return len(self._parts)

        def getParticleParameters(self, k):
            return self._parts[k]

    class CustomBondForce(_BaseForce):
        def addBond(self, *args):
            pass

    class CustomAngleForce(_BaseForce):
        def addAngle(self, *args):
            pass

    class CustomTorsionForce(_BaseForce):
        def addTorsion(self, *args):
            pass

    class CustomCompoundBondForce(_BaseForce):
        def addBond(self, *args):
            pass

    class CustomCentroidBondForce(_BaseForce):
        def addGroup(self, *args):
            pass

        def addBond(self, *args):
            pass

    class CustomCVForce(_BaseForce):
        def addCollectiveVariable(self, *args):
            pass

    class CustomNonbondedForce(_BaseForce):
        CutoffPeriodic = 2
        CutoffNonPeriodic = 4

        def __init__(self, expr):
            super().__init__()
            self._pp = []

        def addParticle(self, params):
            self._pp.append(list(params))

        def getParticleParameters(self, i):
            return self._pp[i]

    class RMSDForce(_BaseForce):
        pass

    class CMAPTorsionForce(_BaseForce):
        def addMap(self, *args):
            pass

        def addTorsion(self, *args):
            pass

    class RBTorsionForce(_BaseForce):
        def addTorsion(self, *args):
            pass

    class CustomHbondForce(_BaseForce):
        pass

    class CustomGBForce(_BaseForce):
        ParticlePair = 0

    class GBSAOBCForce(_BaseForce):
        pass

    class Continuous1DFunction:
        def __init__(self, *args):
            pass

    class Continuous2DFunction:
        def __init__(self, *args):
            pass

        def setFunctionParameters(self, *args):
            pass

    class Discrete1DFunction:
        def __init__(self, *args):
            pass

    class Discrete2DFunction:
        def __init__(self, *args):
            pass

    class VirtualSite:
        def __init__(self, particles, weights):
            self._p = list(particles)
            self._w = list(weights)

        def getNumParticles(self):
            return len(self._p)

        def getParticle(self, j):
            return self._p[j]

        def getWeight(self, j):
            return self._w[j]

    class OutOfPlaneSite(VirtualSite):
        def getWeight12(self):
            return 0.5

        def getWeight13(self):
            return 0.5

        def getWeightCross(self):
            return 0.1

    class LocalCoordinatesSite(VirtualSite):
        def __init__(self, p1, p2, p3, *args):
            super().__init__([p1, p2, p3], [1.0, 0.0, 0.0])

    class SymmetrySite(VirtualSite):
        def __init__(self, p, *args):
            super().__init__([p], [1.0])

    class FakeSystem:
        def __init__(self, n=num_atoms, vsites=()):
            self._masses = [12.0] * n
            self._forces = [
                NonbondedForce(),
                HarmonicBondForce(),
                HarmonicAngleForce(),
                PeriodicTorsionForce(),
                CMMotionRemover(),
            ]
            self._constraints = []
            self._box = (FakeVec3(4.0, 0.0, 0.0), FakeVec3(0.0, 4.0, 0.0), FakeVec3(0.0, 0.0, 4.0))
            self._vsites = {}
            for k in vsites:
                self._masses[k] = 0.0
                self._vsites[k] = VirtualSite([k - 3, k - 2, k - 1], [0.8, 0.1, 0.1])

        def getNumParticles(self):
            return len(self._masses)

        def getParticleMass(self, i):
            return FakeQuantity(self._masses[i])

        def addParticle(self, m):
            self._masses.append(m.val if isinstance(m, FakeQuantity) else float(m))

        def getNumConstraints(self):
            return len(self._constraints)

        def getConstraintParameters(self, k):
            return self._constraints[k]

        def addConstraint(self, i, j, d):
            self._constraints.append((i, j, d))

        def getNumForces(self):
            return len(self._forces)

        def getForce(self, i):
            return self._forces[i]

        def getForces(self):
            return list(self._forces)

        def addForce(self, f):
            self._forces.append(f)

        def removeForce(self, i):
            self._forces.pop(i)

        def getDefaultPeriodicBoxVectors(self):
            return self._box

        def setDefaultPeriodicBoxVectors(self, a, b, c):
            self._box = (a, b, c)

        def isVirtualSite(self, k):
            return k in self._vsites

        def getVirtualSite(self, k):
            return self._vsites[k]

        def setVirtualSite(self, k, vs):
            self._vsites[k] = vs

    class FakeIntegrator:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.total_steps = 0
            self.ctx = None

        def step(self, n):
            self.total_steps += n
            if self.ctx is not None:
                self.ctx.steps += n
                self.ctx.step_calls.append(n)

        def setRandomNumberSeed(self, s):
            self._seed = s

        def setConstraintTolerance(self, tol):
            self._ctol = tol

    class OmmNonbondedForce(_BaseForce):
        def __init__(self, nb, **kwargs):
            super().__init__()
            self.nb = nb
            self.kwargs = kwargs

    class OmmLangevinMiddleIntegrator(FakeIntegrator):
        pass

    class OmmVerletIntegrator(FakeIntegrator):
        pass

    class OmmNoseHooverIntegrator(FakeIntegrator):
        pass

    class FakeState:
        def __init__(self, pos, vel, forces, pe, ke, box):
            self._pos = pos
            self._vel = vel
            self._forces = forces
            self._pe = pe
            self._ke = ke
            self._box = box

        def getPositions(self, asNumpy=False):
            return FakeQuantity(self._pos.copy())

        def getVelocities(self, asNumpy=False):
            return FakeQuantity(self._vel.copy())

        def getForces(self, asNumpy=False):
            return FakeQuantity(self._forces.copy())

        def getPotentialEnergy(self):
            return FakeQuantity(self._pe)

        def getKineticEnergy(self):
            return FakeQuantity(self._ke)

        def getPeriodicBoxVectors(self, asNumpy=False):
            if asNumpy:
                return FakeQuantity(np.array([v.value_in_unit(None) for v in self._box], dtype=float))
            return self._box

        def getPeriodicBoxVolume(self):
            m = np.array([v.value_in_unit(None) for v in self._box], dtype=float)
            return FakeQuantity(float(m[0, 0] * m[1, 1] * m[2, 2]))

    ctx_counter = [0]

    class FakeContext:
        def __init__(self, system, integrator, platform, props=None):
            ctx_counter[0] += 1
            self.id = ctx_counter[0]
            self.system = system
            self.integrator = integrator
            self.integrator.ctx = self
            self.platform = platform
            self.props = dict(props or {})
            self.is_omm = any(isinstance(f, OmmNonbondedForce) for f in system.getForces())
            self.n = system.getNumParticles()
            self.pos = np.arange(self.n * 3, dtype=float).reshape(self.n, 3) * 0.05
            self.vel = np.zeros((self.n, 3), dtype=float)
            self.box = system.getDefaultPeriodicBoxVectors()
            self.params = {}
            self.steps = 0
            self.step_calls = []
            self.state_calls = 0
            self.set_pos_calls = 0
            self.baro_calls = 0
            self.checkpoints_loaded = 0

        def getSystem(self):
            return self.system

        def getIntegrator(self):
            return self.integrator

        def setPositions(self, pos):
            self.set_pos_calls += 1
            arr = pos.value_in_unit(unit.nanometer) if hasattr(pos, "value_in_unit") else pos
            self.pos = np.array(arr, dtype=float)

        def setVelocities(self, vel):
            arr = vel.value_in_unit(unit.nanometer) if hasattr(vel, "value_in_unit") else vel
            self.vel = np.array(arr, dtype=float)

        def setVelocitiesToTemperature(self, T, seed=1):
            self.vel = np.ones((self.n, 3), dtype=float) * 0.1

        def setPeriodicBoxVectors(self, a, b, c):
            self.box = (a, b, c)

        def setParameter(self, k, v):
            self.params[k] = v

        def setState(self, st):
            self.setPositions(st.getPositions(asNumpy=True))
            self.setVelocities(st.getVelocities(asNumpy=True))

        def createCheckpoint(self):
            return (self.pos.copy(), self.vel.copy())

        def loadCheckpoint(self, ck):
            self.checkpoints_loaded += 1
            self.pos = ck[0].copy()
            self.vel = ck[1].copy()

        def applyConstraints(self, tol):
            pass

        def applyVelocityConstraints(self, tol):
            pass

        def getMolecules(self):
            return [tuple(range(i, min(i + 3, self.n))) for i in range(0, self.n, 3)]

        def getState(self, **kwargs):
            self.state_calls += 1
            pos = self.pos.copy()
            vel = self.vel.copy()
            forces = np.ones((self.n, 3), dtype=float) * 10.0
            m = np.array([v.value_in_unit(None) for v in self.box], dtype=float)
            vol = float(m[0, 0] * m[1, 1] * m[2, 2])
            pe = -1000.0 + extra_baro_energy_scale * (vol - 64.0)
            dof = max(1, 3 * (self.n - len(self.system._vsites)) - self.system.getNumConstraints() - 3)
            ke = 0.5 * 300.0 * 0.00831446261815324 * dof
            box = self.box
            if state_hook is not None:
                res = state_hook(self, kwargs, pos, vel, forces, pe, ke, box)
                if res is not None:
                    pos, vel, forces, pe, ke, box = res
            return FakeState(pos, vel, forces, pe, ke, box)

    class FakePlatform:
        def __init__(self, name):
            self._name = name

        def getName(self):
            return self._name

        @staticmethod
        def getPlatformByName(name):
            return FakePlatform(name)

        @staticmethod
        def getNumPlatforms():
            return 2

        @staticmethod
        def getPlatform(k):
            return FakePlatform(("Reference", "CPU")[k])

    class FakeXmlSerializer:
        @staticmethod
        def clone(obj):
            return copy.deepcopy(obj)

    mm.System = FakeSystem
    mm.NonbondedForce = NonbondedForce
    mm.HarmonicBondForce = HarmonicBondForce
    mm.HarmonicAngleForce = HarmonicAngleForce
    mm.PeriodicTorsionForce = PeriodicTorsionForce
    mm.CMMotionRemover = CMMotionRemover
    mm.MonteCarloBarostat = MonteCarloBarostat
    mm.MonteCarloAnisotropicBarostat = MonteCarloAnisotropicBarostat
    mm.MonteCarloMembraneBarostat = MonteCarloMembraneBarostat
    mm.MonteCarloFlexibleBarostat = MonteCarloFlexibleBarostat
    mm.CustomExternalForce = CustomExternalForce
    mm.CustomBondForce = CustomBondForce
    mm.CustomAngleForce = CustomAngleForce
    mm.CustomTorsionForce = CustomTorsionForce
    mm.CustomCompoundBondForce = CustomCompoundBondForce
    mm.CustomCentroidBondForce = CustomCentroidBondForce
    mm.CustomCVForce = CustomCVForce
    mm.CustomNonbondedForce = CustomNonbondedForce
    mm.RMSDForce = RMSDForce
    mm.CMAPTorsionForce = CMAPTorsionForce
    mm.RBTorsionForce = RBTorsionForce
    mm.CustomHbondForce = CustomHbondForce
    mm.CustomGBForce = CustomGBForce
    mm.GBSAOBCForce = GBSAOBCForce
    mm.Continuous1DFunction = Continuous1DFunction
    mm.Continuous2DFunction = Continuous2DFunction
    mm.Discrete1DFunction = Discrete1DFunction
    mm.Discrete2DFunction = Discrete2DFunction
    mm.OutOfPlaneSite = OutOfPlaneSite
    mm.LocalCoordinatesSite = LocalCoordinatesSite
    mm.SymmetrySite = SymmetrySite
    mm.VerletIntegrator = FakeIntegrator
    mm.LangevinMiddleIntegrator = FakeIntegrator
    mm.NoseHooverIntegrator = FakeIntegrator
    mm.MTSIntegrator = FakeIntegrator
    mm.Context = FakeContext
    mm.Platform = FakePlatform
    mm.XmlSerializer = FakeXmlSerializer
    mm.LocalEnergyMinimizer = types.SimpleNamespace(minimize=lambda *args, **kwargs: None)

    class FakeForceField:
        def __init__(self, *args):
            self.args = args

        def createSystem(self, *args, **kwargs):
            vs = vsites_idx if vsites_idx else (3, 7, 11)
            return FakeSystem(n=num_atoms, vsites=vs)

    class FakeModeller:
        def __init__(self, top, pos):
            self.topology = top
            self.positions = FakeQuantity(np.arange(num_atoms * 3, dtype=float).reshape(num_atoms, 3) * 0.05)

        def addSolvent(self, *args, **kwargs):
            pass

    app.ForceField = FakeForceField
    app.Modeller = FakeModeller
    app.Topology = lambda: object()
    app.PME = NonbondedForce.PME
    app.HBonds = "HBonds"
    app.AllBonds = "AllBonds"
    app.HAngles = "HAngles"
    app.NoCutoff = NonbondedForce.NoCutoff
    app.CutoffNonPeriodic = NonbondedForce.CutoffNonPeriodic

    systems = types.ModuleType("systems")

    def make_system(name, cutoff, tol, hmass, amber_suite, constraints=None):
        s = FakeSystem(n=num_atoms, vsites=vsites_idx)
        pos = FakeQuantity(np.arange(num_atoms * 3, dtype=float).reshape(num_atoms, 3) * 0.05)
        return s, pos, s.getDefaultPeriodicBoxVectors()

    systems.make = make_system

    omm_openmm = types.ModuleType("omm_openmm")
    omm_openmm.NonbondedForce = OmmNonbondedForce
    omm_openmm.LangevinMiddleIntegrator = OmmLangevinMiddleIntegrator
    omm_openmm.VerletIntegrator = OmmVerletIntegrator
    omm_openmm.NoseHooverIntegrator = OmmNoseHooverIntegrator
    omm_openmm.updateParametersInContext = lambda *args, **kwargs: None
    omm_openmm.native_loop = native_loop_fn or (
        lambda c: (bool(c.integrator.kwargs.get("native_loop", True)), "")
    )

    def _baro_state(c):
        c.baro_calls += 1
        if barostat_hook is not None:
            return barostat_hook(c)
        return None

    omm_openmm.barostat_state = _baro_state

    return {
        "openmm": mm,
        "openmm.unit": unit,
        "openmm.app": app,
        "systems": systems,
        "omm_openmm": omm_openmm,
    }


def run_script(script_path, argv, env_modules):
    buf = io.StringIO()
    code = 0
    with (
        mock.patch.dict(sys.modules, env_modules),
        mock.patch.object(sys, "argv", [script_path] + list(argv)),
        contextlib.redirect_stdout(buf),
    ):
        try:
            runpy.run_path(script_path, run_name="__main__")
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, buf.getvalue()


def _make_baro_state(
    *,
    rnd,
    kind="iso",
    last_tight=False,
    last_accepted=False,
    tried_per_round=3,
    e_new=0.0,
    e_old=0.0,
    e_volume=0.0,
    dV=0.5,
    box_diag=(4.0, 4.0, 4.0),
    override_box=None,
):
    old = [box_diag[0], box_diag[1], box_diag[2], 0.0, 0.0, 0.0]
    V = old[0] * old[1] * old[2]
    ax = 0
    if kind == "iso":
        r = (V + dV) / V
        f = [r ** (1.0 / 3.0)] * 3
    elif kind in ("aniso", "aniso-xy"):
        r = (V + dV) / V
        f = [r, 1.0, 1.0]
    elif kind == "membrane-tension":
        sxy = 1.002
        f = [sxy, sxy, 1.0 / (sxy * sxy)]
        dV = 0.0
    elif kind in ("membrane", "membrane-zfixed"):
        r = (V + dV) / V
        f = [r ** 0.5, r ** 0.5, 1.0]
    else:
        r = (V + dV) / V
        f = [r ** (1.0 / 3.0)] * 3
    trial = [old[0] * f[0], old[1] * f[1], old[2] * f[2], 0.0, 0.0, 0.0]
    dA = old[0] * old[1] * (f[0] * f[1] - 1.0)
    if last_tight:
        tried, tight = 0, 3 * rnd
    else:
        tried, tight = tried_per_round * rnd, 0
    return {
        "tried": tried,
        "accepted": tried if last_accepted else 0,
        "tight": tight,
        "volume_scale": [0.5, 0.5, 0.5],
        "last_accepted": last_accepted,
        "last_tight": last_tight,
        "last_axis": ax,
        "last_scale": f,
        "last_dV": dV,
        "last_dA": dA,
        "last_e_old": e_old,
        "last_e_new": e_new,
        "e_volume": e_volume,
        "last_box_old": old,
        "last_box_trial": trial,
        "box": list(override_box) if override_box is not None else old,
    }


def _baro_kind_of(system):
    mm = sys.modules["openmm"]
    for f in system.getForces():
        if isinstance(f, mm.MonteCarloFlexibleBarostat):
            return "flexible"
        if isinstance(f, mm.MonteCarloAnisotropicBarostat):
            return "aniso"
        if isinstance(f, mm.MonteCarloMembraneBarostat):
            return "membrane"
        if isinstance(f, mm.MonteCarloBarostat):
            return "iso"
    return "iso"


def _report_status(output, case_name):
    for line in output.splitlines():
        if line.startswith(f"{case_name:<22} "):
            tag = line[23:27].strip()
            return tag
    return None


class TestParityGates(unittest.TestCase):
    def test_multi_device_rejects_non_leading_nan_and_inf_and_energy_nan(self):
        # Healthy finite baseline passes
        env = _make_base_env()
        code, out = run_script(PARITY_SCRIPT, ["--only=multi-device"], env)
        self.assertEqual(code, 0, out)
        self.assertEqual(_report_status(out, "multi-device"), "ok")

        # Non-leading NaN, +inf, -inf in evaluation 2 of 5 (index 1) must FAIL
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val):
                def hook(c, kw, pos, vel, forces, pe, ke, box, val=bad_val):
                    if c.props.get("DeviceIndex") == "0,0" and kw.get("getForces") and c.state_calls == 2:
                        forces = forces.copy()
                        forces[0, 0] = val
                    return pos, vel, forces, pe, ke, box

                code, out = run_script(PARITY_SCRIPT, ["--only=multi-device"], _make_base_env(state_hook=hook))
                self.assertEqual(code, 1, out)
                self.assertEqual(_report_status(out, "multi-device"), "FAIL")

        # Non-leading NaN in energy on evaluation 2 (finite on evaluation 5) must FAIL
        def e_hook(c, kw, pos, vel, forces, pe, ke, box):
            if c.props.get("DeviceIndex") == "0,0" and kw.get("getEnergy") and c.state_calls == 2:
                pe = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(PARITY_SCRIPT, ["--only=multi-device"], _make_base_env(state_hook=e_hook))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "multi-device"), "FAIL")

    def test_compare_control_rejects_nonfinite_stock_mixed(self):
        # Baseline reaction-field passes
        code, out = run_script(PARITY_SCRIPT, ["--only=reaction-field"], _make_base_env())
        self.assertEqual(code, 0, out)

        # Mixed-precision control energy = NaN was swallowed by max(ediff, 2 * abs(nan))
        def nan_em(c, kw, pos, vel, forces, pe, ke, box):
            if not c.is_omm and c.props.get("Precision") == "mixed":
                pe = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(PARITY_SCRIPT, ["--only=reaction-field"], _make_base_env(state_hook=nan_em))
        self.assertEqual(code, 1, out)

        # Mixed-precision control forces = inf widened frel to inf
        def inf_ctl(c, kw, pos, vel, forces, pe, ke, box):
            if not c.is_omm and c.props.get("Precision") == "mixed":
                forces = forces.copy()
                forces[0, 0] = float("inf")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(PARITY_SCRIPT, ["--only=reaction-field"], _make_base_env(state_hook=inf_ctl))
        self.assertEqual(code, 1, out)

    def test_drift_ok_rejects_nonfinite_stock_fluctuation(self):
        # Baseline passes
        code, out = run_script(PARITY_SCRIPT, ["--only=nonperiodic-run"], _make_base_env())
        self.assertEqual(code, 0, out)

        # Stock energy = inf causes fs = inf / nan -> must FAIL
        def inf_stock(c, kw, pos, vel, forces, pe, ke, box):
            if not c.is_omm and c.state_calls == 2:
                pe = float("inf")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(PARITY_SCRIPT, ["--only=nonperiodic-run"], _make_base_env(state_hook=inf_stock))
        self.assertEqual(code, 1, out)

    def test_only_filter_unmatched_and_system_guarded_fail(self):
        # Valid single case passes
        code, out = run_script(PARITY_SCRIPT, ["--only=default"], _make_base_env())
        self.assertEqual(code, 0, out)
        self.assertEqual(_report_status(out, "default"), "ok")

        # Typo fails with exit 1
        code, out = run_script(PARITY_SCRIPT, ["--only=no_such_case"], _make_base_env())
        self.assertEqual(code, 1, out)
        self.assertIn("no_such_case", out)

        # System-guarded triclinic on non-dhfr system must FAIL as unmatched
        code, out = run_script(PARITY_SCRIPT, ["--system=apoa1", "--only=triclinic"], _make_base_env())
        self.assertEqual(code, 1, out)
        self.assertIn("triclinic", out)

        # Malformed empty token fails
        code, out = run_script(PARITY_SCRIPT, ["--only=,"], _make_base_env())
        self.assertEqual(code, 1, out)

    def test_exit_code_does_not_wrap_mod_256(self):
        # 256 unmatched --only names -> 256 entries if reported individually; also test direct fails list
        # Use 256 failing cases via compare() by injecting nan forces across repeated runs? Simpler: check
        # script exit status directly by feeding 256 failing cases? Even better: verify the exit formula
        # with 256 unique unmatched filters isn't 256 separate fails, so patch report to record 256 fails.
        env = _make_base_env()
        real_print = print
        injected = [False]

        def hook(c, kw, pos, vel, forces, pe, ke, box):
            if c.is_omm and not injected[0]:
                injected[0] = True
                forces = forces.copy()
                forces[0, 0] = float("nan")
            return pos, vel, forces, pe, ke, box

        env = _make_base_env(state_hook=hook)
        # Verify single failure exits 1; and verify via AST/exec of tail with 256 fails that exit is 1
        code, _ = run_script(PARITY_SCRIPT, ["--only=default"], env)
        self.assertEqual(code, 1)
        with open(PARITY_SCRIPT) as fh:
            src = fh.read()
        self.assertIn("sys.exit(1 if fails else 0)", src)
        self.assertNotIn("sys.exit(len(fails))", src)
        _ = real_print


class TestIntegratorGates(unittest.TestCase):
    def test_control_rejects_nonfinite(self):
        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=control"], _make_base_env())
        self.assertEqual(code, 0, out)
        self.assertEqual(_report_status(out, "control"), "ok")

        def nan_pos(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 2 and kw.get("getPositions"):
                pos = pos.copy()
                pos[0, 0] = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=control"], _make_base_env(state_hook=nan_pos))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "control"), "FAIL")

    def test_tune_rejects_non_leading_nan_forces_and_energy(self):
        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=tune"], _make_base_env())
        self.assertEqual(code, 0, out)
        self.assertEqual(_report_status(out, "tune"), "ok")

        # Snapshot 2 (state_calls == 2 on tune context id == 2) has NaN force
        def nan_f(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 2 and kw.get("getForces") and c.state_calls == 2:
                forces = forces.copy()
                forces[1, 0] = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=tune"], _make_base_env(state_hook=nan_f))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "tune"), "FAIL")

        # Snapshot 2 has NaN energy
        def nan_e(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 2 and kw.get("getForces") and c.state_calls == 2:
                pe = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=tune"], _make_base_env(state_hook=nan_e))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "tune"), "FAIL")

    def test_npt_forces_rejects_non_leading_nan_in_worst_wctl_edif(self):
        def make_hook(mode):
            def hook(c, kw, pos, vel, forces, pe, ke, box):
                # Give volume change between start (steps==0) and end (steps>0)
                if c.id >= 2 and c.steps >= 3000 and not kw.get("getForces"):
                    box = (FakeVec3(4.1, 0.0, 0.0), FakeVec3(0.0, 4.0, 0.0), FakeVec3(0.0, 0.0, 4.0))
                # Block 2 (non-leading): c.steps == 500; set_pos_calls is 3 at running state,
                # 4 at first rebuild (fr[0]), and 5 at second rebuild (fr[1])
                if c.id == 2 and c.steps == 500 and kw.get("getForces"):
                    if mode == "worst" and c.set_pos_calls == 3:
                        forces = forces.copy()
                        forces[0, 0] = float("nan")
                    elif mode == "wctl" and c.set_pos_calls == 5:
                        # Second rebuild produces NaN -> wctl becomes inf, must NOT pass worst < 3*inf
                        forces = forces.copy()
                        forces[0, 0] = float("nan")
                    elif mode == "edif" and c.set_pos_calls == 3:
                        pe = float("nan")
                return pos, vel, forces, pe, ke, box
            return hook

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=npt-forces"], _make_base_env(state_hook=make_hook("ok")))
        self.assertEqual(code, 0, out)

        for mode in ("worst", "wctl", "edif"):
            with self.subTest(mode=mode):
                code, out = run_script(INTEGRATOR_SCRIPT, ["--only=npt-forces"], _make_base_env(state_hook=make_hook(mode)))
                self.assertEqual(code, 1, out)
                self.assertEqual(_report_status(out, "npt-forces device"), "FAIL")

    def test_box_keep_rejects_nan_in_f1_mask_fk_and_f2_control(self):
        # Healthy finite baseline including high-force atoms (|f1| >= 1e4) passes
        def base_hook(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 2 and kw.get("getForces"):
                forces = forces.copy()
                forces[0] = [2e4, 0.0, 0.0]  # finite high-force atom excluded by norm < 1e4
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=box-keep"], _make_base_env(state_hook=base_hook))
        self.assertEqual(code, 0, out)
        self.assertEqual(_report_status(out, "box-keep"), "ok")

        # 1) f1 has NaN on atom 1 (previously silently dropped by norm < 1e4!)
        # Per scale: rebuilt(X) [1], F() -> fk [2], rebuilt(x) -> f1 [3], rebuilt(x) -> f2 [4]
        def nan_in_f1(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 2 and kw.get("getForces"):
                forces = forces.copy()
                # 2nd scale (non-leading): getForces call #7 is f1
                if c.state_calls == 8:
                    forces[1, 0] = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=box-keep"], _make_base_env(state_hook=nan_in_f1))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "box-keep"), "FAIL")

        # 2) fk has NaN on high-force atom (where |f1| >= 1e4) on a non-leading scale
        def nan_in_fk_high_force(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 2 and kw.get("getForces"):
                forces = forces.copy()
                forces[0] = [2e4, 0.0, 0.0]
                if c.state_calls == 7:
                    forces[0, 0] = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=box-keep"], _make_base_env(state_hook=nan_in_fk_high_force))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "box-keep"), "FAIL")

        # 3) f2 has NaN on non-leading scale -> wctl = inf must NOT pass worst < 4*wctl + 0.01
        def nan_in_f2(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 2 and kw.get("getForces") and c.state_calls == 9:
                forces = forces.copy()
                forces[1, 0] = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=box-keep"], _make_base_env(state_hook=nan_in_f2))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "box-keep"), "FAIL")

    def test_checkpoint_rejects_non_leading_nan_replay(self):
        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=checkpoint"], _make_base_env())
        self.assertEqual(code, 0, out)
        self.assertEqual(_report_status(out, "checkpoint"), "ok")

        # Run 0 & 1 match (pair i=0 is 0.0), run 2 has NaN (non-leading pair i=1!)
        def nan_third_replay(c, kw, pos, vel, forces, pe, ke, box):
            if c.is_omm and c.checkpoints_loaded == 3 and kw.get("getPositions"):
                pos = pos.copy()
                pos[0, 0] = float("nan")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=checkpoint"], _make_base_env(state_hook=nan_third_replay))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "checkpoint"), "FAIL")

    def test_seed_rejects_inf_distance(self):
        def finite_seed(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 3 and kw.get("getPositions"):
                pos = pos + 0.1
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=seed"], _make_base_env(state_hook=finite_seed))
        self.assertEqual(code, 0, out)

        def inf_seed(c, kw, pos, vel, forces, pe, ke, box):
            if c.id == 3 and kw.get("getPositions"):
                pos = pos.copy()
                pos[0, 0] = float("inf")
            return pos, vel, forces, pe, ke, box

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=seed"], _make_base_env(state_hook=inf_seed))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "seed"), "FAIL")

    def test_vsites_rejects_non_leading_nan_site(self):
        # Place sites at exact weighted averages except optional NaN on 2nd site (k=7)
        def make_vsite_hook(bad_second):
            def hook(c, kw, pos, vel, forces, pe, ke, box):
                if kw.get("getPositions"):
                    pos = pos.copy()
                    for k in (3, 7, 11):
                        pos[k] = 0.8 * pos[k - 3] + 0.1 * pos[k - 2] + 0.1 * pos[k - 1]
                    if bad_second and c.id == 2:
                        pos[7, 0] = float("nan")
                return pos, vel, forces, pe, ke, box
            return hook

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=vsites"], _make_base_env(state_hook=make_vsite_hook(False), vsites_idx=(3, 7, 11)))
        self.assertEqual(_report_status(out, "vsites"), "ok", out)

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=vsites"], _make_base_env(state_hook=make_vsite_hook(True), vsites_idx=(3, 7, 11)))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "vsites"), "FAIL")

    def test_barostat_parity_gates_attempted_rejected_vs_never_exercised_and_nan(self):
        """For cv, pair, tight, double, and external barostat parity gates:
        - Attempted-and-rejected (last_tight=False, last_accepted=False, 0 accepted) -> PASSES!
        - Never exercised (all last_tight=True) -> FAILS!
        - Never exercised (tried == 0, stale last_tight=False) -> FAILS!
        - Non-leading NaN (round 2) -> FAILS!
        - None barostat_state -> FAILS cleanly without crash!
        """
        cases = [
            ("cv", "cv barostat", 0.0),
            ("pair", "pair barostat lj", 0.0),
            ("tight", "tight barostat", 0.0),
            ("double", "double barostat plain", 0.0),
            ("external", "external barostat", 400.0),
        ]

        for only_flag, report_name, energy_scale in cases:
            for scenario in ("rejected_zero_accepted", "all_tight", "zero_tried", "non_leading_nan", "none_state"):
                with self.subTest(case=report_name, scenario=scenario):
                    def baro_hook(c, sc=scenario, esc=energy_scale):
                        if sc == "none_state":
                            return None
                        rnd = c.baro_calls
                        dV = 0.5
                        de = esc * dV
                        if sc == "rejected_zero_accepted":
                            return _make_baro_state(rnd=rnd, last_tight=False, last_accepted=False, e_new=de, dV=dV)
                        if sc == "all_tight":
                            return _make_baro_state(rnd=rnd, last_tight=True, last_accepted=False, e_new=de, dV=dV)
                        if sc == "zero_tried":
                            return _make_baro_state(rnd=rnd, last_tight=False, last_accepted=False, tried_per_round=0, e_new=de, dV=dV)
                        if sc == "non_leading_nan":
                            return _make_baro_state(
                                rnd=rnd,
                                last_tight=False,
                                last_accepted=False,
                                e_new=float("nan") if rnd == 2 else de,
                                dV=dV,
                            )
                        raise AssertionError(sc)

                    n_atoms = 450 if only_flag in ("cv", "double") else 12
                    env = _make_base_env(
                        num_atoms=n_atoms,
                        barostat_hook=baro_hook,
                        extra_baro_energy_scale=energy_scale,
                    )
                    code, out = run_script(INTEGRATOR_SCRIPT, [f"--only={only_flag}"], env)
                    status = _report_status(out, report_name)
                    if scenario == "rejected_zero_accepted":
                        self.assertEqual(status, "ok", out)
                    else:
                        self.assertEqual(status, "FAIL", out)
                        self.assertEqual(code, 1, out)

    def test_barostat_move_rejected_passes_and_nan_tight_bugs_fail(self):
        # 1) All attempted & rejected (0 accepted!) passes barostat-move iso & vsites!
        def baro_rejected(c):
            kind = _baro_kind_of(c.system)
            # For barostat-move steps (frequency=30, steps==42), let seed 1 accept and seed 2 reject
            if c.steps == 42:
                acc = (c.id % 2 == 0)
                return _make_baro_state(rnd=1, kind=kind, last_tight=False, last_accepted=acc, tried_per_round=1, dV=0.5)
            # Give positive w (e_new=500) so w > 0 and last_accepted=False satisfies OpenMM's rule
            return _make_baro_state(rnd=c.baro_calls, kind=kind, last_tight=False, last_accepted=False, e_new=0.0, dV=0.5)

        # Match energy(xn)-energy(xo) == 0 with positive P*dV - N*kT*ln(Vn/V)? Wait: N=4 mols, kT=2.49,
        # ln(64.5/64) = 0.00778 -> -N*kT*ln = -0.077, P*dV = 0.03 -> w ~ -0.047 (inside (-0.2, 30*kT)), so
        # last_accepted=False is valid AND e_new == 0 matches ref == 0!
        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=barostat-move"], _make_base_env(barostat_hook=baro_rejected))
        self.assertEqual(_report_status(out, "barostat-move iso"), "ok", out)
        self.assertEqual(_report_status(out, "barostat-move aniso"), "ok", out)
        self.assertEqual(_report_status(out, "barostat-move flexible"), "ok", out)
        self.assertEqual(_report_status(out, "barostat-move vsites"), "ok", out)

        # 2) Non-leading NaN in box[1] fails boxok on barostat-move iso
        def baro_nan_box(c):
            kind = _baro_kind_of(c.system)
            if c.steps == 42:
                return _make_baro_state(rnd=1, kind=kind, last_tight=False, last_accepted=False, tried_per_round=1)
            ov = [4.0, float("nan"), 4.0, 0.0, 0.0, 0.0] if (kind == "iso" and c.baro_calls == 2) else None
            return _make_baro_state(rnd=c.baro_calls, kind=kind, last_tight=False, last_accepted=False, override_box=ov)

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=barostat-move"], _make_base_env(barostat_hook=baro_nan_box))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "barostat-move iso"), "FAIL", out)

        # 3) w = NaN on non-tight rejected move (non-leading round 2) fails wok & worst
        def baro_nan_w(c):
            kind = _baro_kind_of(c.system)
            if c.steps == 42:
                return _make_baro_state(rnd=1, kind=kind, last_tight=False, last_accepted=False, tried_per_round=1)
            e_new = float("nan") if (kind == "iso" and c.baro_calls == 2) else 0.0
            return _make_baro_state(rnd=c.baro_calls, kind=kind, last_tight=False, last_accepted=False, e_new=e_new)

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=barostat-move"], _make_base_env(barostat_hook=baro_nan_w))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "barostat-move iso"), "FAIL", out)
        self.assertIn("choice as OpenMM's rule has them: NO", out)

        # 3b) w = NaN on flexible barostat with FINITE worst=0.0 (negative trial[1] makes log(neg)=nan)
        # proves wok itself rejects w=nan even when worst is finite!
        def baro_flex_nan_w(c):
            kind = _baro_kind_of(c.system)
            if c.steps == 42:
                return _make_baro_state(rnd=1, kind=kind, last_tight=False, last_accepted=False, tried_per_round=1)
            st = _make_baro_state(rnd=c.baro_calls, kind=kind, last_tight=False, last_accepted=False)
            if kind == "flexible" and c.baro_calls == 2:
                # trial[0] < 0 and trial[1] < 0 => Vn > 0 (log(Vn/V) finite),
                # but trial[0]^2 * trial[1] < 0 => log(...) = nan -> w = nan while worst stays 0.0!
                st["last_box_trial"][0] = -st["last_box_trial"][0]
                st["last_box_trial"][1] = -st["last_box_trial"][1]
                st["last_scale"][0] = -st["last_scale"][0]
                st["last_scale"][1] = -st["last_scale"][1]
            return st

        with np.errstate(invalid="ignore"):
            code, out = run_script(INTEGRATOR_SCRIPT, ["--only=barostat-move"], _make_base_env(barostat_hook=baro_flex_nan_w))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "barostat-move flexible"), "FAIL", out)
        self.assertIn("MonteCarloFlexibleBarostat", out)
        self.assertIn("within 0.0000 kJ/mol; the scales, dA and the choice as OpenMM's rule has them: NO", out)

        # 4) last_tight=True with last_accepted=True must fail wok
        def baro_tight_accepted(c):
            kind = _baro_kind_of(c.system)
            if c.steps == 42:
                return _make_baro_state(rnd=1, kind=kind, last_tight=False, last_accepted=False, tried_per_round=1)
            if kind == "aniso" and c.baro_calls == 2:
                st = _make_baro_state(rnd=c.baro_calls, kind=kind, last_tight=False, last_accepted=True)
                st["last_tight"] = True
                return st
            return _make_baro_state(rnd=c.baro_calls, kind=kind, last_tight=False, last_accepted=False)

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=barostat-move"], _make_base_env(barostat_hook=baro_tight_accepted))
        self.assertEqual(code, 1, out)
        self.assertEqual(_report_status(out, "barostat-move aniso"), "FAIL", out)

        # 5) barostat-move vsites: all tight (0 exercised) and non-leading NaN both fail
        for bad_vs in ("all_tight", "nan_round2"):
            with self.subTest(bad_vs=bad_vs):
                def baro_vs(c, mode=bad_vs):
                    kind = _baro_kind_of(c.system)
                    if c.steps == 42:
                        return _make_baro_state(rnd=1, kind=kind, last_tight=False, last_accepted=False, tried_per_round=1)
                    if c.system._vsites:
                        if mode == "all_tight":
                            return _make_baro_state(rnd=c.baro_calls, kind=kind, last_tight=True, last_accepted=False)
                        return _make_baro_state(
                            rnd=c.baro_calls,
                            kind=kind,
                            last_tight=False,
                            last_accepted=False,
                            e_new=float("nan") if c.baro_calls == 2 else 0.0,
                        )
                    return _make_baro_state(rnd=c.baro_calls, kind=kind, last_tight=False, last_accepted=False)

                code, out = run_script(INTEGRATOR_SCRIPT, ["--only=barostat-move"], _make_base_env(barostat_hook=baro_vs))
                self.assertEqual(code, 1, out)
                self.assertEqual(_report_status(out, "barostat-move vsites"), "FAIL", out)

    def test_only_filter_unmatched_and_mod256_exit(self):
        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=barostat_move"], _make_base_env())
        self.assertEqual(code, 1, out)
        self.assertIn("barostat_move", out)

        code, out = run_script(INTEGRATOR_SCRIPT, ["--only=,"], _make_base_env())
        self.assertEqual(code, 1, out)

        with open(INTEGRATOR_SCRIPT) as fh:
            src = fh.read()
        self.assertIn("sys.exit(1 if fails else 0)", src)
        self.assertNotIn("sys.exit(len(fails))", src)

    def test_external_move_rejects_losing_trial_nan_and_passes_finite_control(self):
        # PLUMB review case (test_integrator.py:617-633):
        # Three accepted trials yielding (err, floor, dF):
        #   - finite_control:    (1, 1, 5), (1, 1, 5), (1, 1, 25)     -> PASS (ok)
        #   - middle_nan_err:    (1, 1, 5), (NaN, 1, 5), (1, 1, 25)   -> FAIL
        #   - middle_nan_floor:  (1, 1, 5), (1, NaN, 5), (1, 1, 25)   -> FAIL
        scenarios = {
            "finite_control": {1: (1.0, 1.0, 5.0), 2: (1.0, 1.0, 5.0), 3: (1.0, 1.0, 25.0)},
            "middle_nan_err": {1: (1.0, 1.0, 5.0), 2: (float("nan"), 1.0, 5.0), 3: (1.0, 1.0, 25.0)},
            "middle_nan_floor": {1: (1.0, 1.0, 5.0), 2: (1.0, float("nan"), 5.0), 3: (1.0, 1.0, 25.0)},
        }
        for name, by_seed in scenarios.items():
            with self.subTest(scenario=name):
                active_seed = [None]
                force_call = [0]

                def baro_hook(c, active_seed=active_seed, force_call=force_call, by_seed=by_seed):
                    # In the 'external move' loop, each seed creates a MonteCarloBarostat with
                    # setRandomNumberSeed(seed) and runs integ.step(27).
                    seed = None
                    for f_ in c.system.getForces():
                        if getattr(f_, "_seed", None) is not None:
                            seed = f_._seed
                            break
                    if seed is not None:
                        active_seed[0] = seed
                        force_call[0] = 0
                        return _make_baro_state(rnd=1, last_tight=False, last_accepted=(seed in by_seed), tried_per_round=1, dV=0.5)
                    # First part of --only=external ('external barostat'): valid rejected moves.
                    dV = 0.5
                    return _make_baro_state(rnd=c.baro_calls, last_tight=False, last_accepted=False, e_new=400.0 * dV, dV=dV)

                def state_hook(c, kw, pos, vel, forces, pe, ke, box, active_seed=active_seed, force_call=force_call, by_seed=by_seed):
                    seed = active_seed[0]
                    if seed not in by_seed:
                        return pos, vel, forces, pe, ke, box
                    err_t, floor_t, dF_t = by_seed[seed]
                    # On c (dt=1e-7, steps==27), test_integrator reads positions & velocities:
                    # got = vel * mass(12.0) / 1e-7. Restrained atom is rf[0]=0; free non-rf atom is 11.
                    if kw.get("getVelocities") and c.steps == 27:
                        vel = np.zeros_like(vel)
                        scale = 1e-7 / 12.0
                        vel[0, 0] = (dF_t + err_t) * scale
                        vel[11, 0] = floor_t * scale
                    elif kw.get("getForces") and c.steps == 0:
                        # Two calls per accepted trial: 1st = Fo (zeros), 2nd = Fn (dF_t/7 on atom 0)
                        force_call[0] += 1
                        forces = np.zeros_like(forces)
                        if force_call[0] % 2 == 0:
                            forces[0, 0] = dF_t / 7.0
                    return pos, vel, forces, pe, ke, box

                env = _make_base_env(
                    num_atoms=12,
                    barostat_hook=baro_hook,
                    state_hook=state_hook,
                    extra_baro_energy_scale=400.0,
                )
                code, out = run_script(INTEGRATOR_SCRIPT, ["--only=external"], env)
                self.assertEqual(_report_status(out, "external barostat"), "ok", out)
                if name == "finite_control":
                    self.assertEqual(_report_status(out, "external move"), "ok", out)
                    self.assertIn("off by 1.0 (every such atom: 1.0) where the move changed the restraints' by 25", out)
                else:
                    self.assertEqual(code, 1, out)
                    self.assertEqual(_report_status(out, "external move"), "FAIL", out)


if __name__ == "__main__":
    unittest.main()
