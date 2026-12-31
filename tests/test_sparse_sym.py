try:
   import opensees as ops
except ModuleNotFoundError:
   import openseespy.opensees as ops
import pytest

# The solver SparseSYM stores the right-hand side of the equations in its own
# order. All results must be the same as with BandGeneral.

COLUMNS = 3
STORIES = 3


def frame():
   ops.wipe()
   ops.model('basic', '-ndm', 2, '-ndf', 3)
   ops.uniaxialMaterial('Steel01', 1, 5000.0, 3.0e6, 0.02)
   ops.uniaxialMaterial('Elastic', 2, 3.0e4)
   ops.section('Aggregator', 1, 2, 'P', 1, 'Mz')
   ops.geomTransf('Linear', 1)
   ops.beamIntegration('Lobatto', 1, 1, 3)

   for i in range(STORIES + 1):
      for j in range(COLUMNS):
         ops.node(10*i + j, 200.0*j, 150.0*i)
         if i == 0:
            ops.fix(j, 1, 1, 1)
         else:
            ops.mass(10*i + j, 0.2, 0.2, 5.0)

   tag = 0
   for i in range(STORIES):
      for j in range(COLUMNS):
         tag += 1
         ops.element('dispBeamColumn', tag, 10*i + j, 10*i + 10 + j, 1, 1)
      for j in range(COLUMNS - 1):
         tag += 1
         ops.element('dispBeamColumn', tag, 10*i + 10 + j, 10*i + 11 + j, 1, 1)


def define_analysis(solver, algorithm='Newton', numberer='RCM', integrator=('Newmark', 0.5, 0.25)):
   ops.constraints('Plain')
   ops.numberer(numberer)
   ops.system(solver)
   ops.test('NormDispIncr', 1.0e-10, 100)
   ops.algorithm(algorithm)
   ops.integrator(*integrator)
   ops.analysis('Static' if integrator[0] == 'LoadControl' else 'Transient')


def dynamic_analysis(solver, algorithm='Newton', damping=None):
   # the columns yield
   frame()
   if damping:
      # before the solver is chosen, so that the modes are right in any case
      ops.eigen(4)
      getattr(ops, damping)(0.05)
   ops.timeSeries('Trig', 1, 0.0, 10.0, 0.7)
   ops.pattern('Plain', 1, 1)
   ops.load(10*STORIES, 400.0, 0.0, 0.0)
   define_analysis(solver, algorithm)

   history = []
   iterations = 0
   for _ in range(80):
      assert ops.analyze(1, 0.02) == 0
      iterations += ops.testIter()
      history.append(ops.nodeDisp(10*STORIES, 1))
   return history, iterations


@pytest.mark.parametrize('numberer', ['Plain', 'RCM'])
def test_eigenvalues(numberer):
   def modes(solver):
      frame()
      define_analysis(solver, numberer=numberer)
      eigenvalues = ops.eigen(3)
      # the sign of a mode shape is arbitrary
      shapes = [[abs(x) for i in range(1, STORIES + 1) for j in range(COLUMNS)
                 for x in ops.nodeEigenvector(10*i + j, mode)] for mode in (1, 2, 3)]
      return eigenvalues, shapes

   eigenvalues, shapes = modes('BandGeneral')
   sparse_eigenvalues, sparse_shapes = modes('SparseSYM')

   assert sparse_eigenvalues == pytest.approx(eigenvalues, rel=1.0e-8)
   for shape, sparse_shape in zip(shapes, sparse_shapes):
      assert sparse_shape == pytest.approx(shape, rel=0.0, abs=1.0e-6*max(shape))


@pytest.mark.parametrize('damping', ['modalDamping', 'modalDampingQ'])
def test_modal_damping(damping):
   history, _ = dynamic_analysis('BandGeneral', damping=damping)
   sparse_history, _ = dynamic_analysis('SparseSYM', damping=damping)

   assert sparse_history == pytest.approx(history, rel=0.0, abs=1.0e-8*max(map(abs, history)))


# These algorithms multiply the right-hand side with the displacement increments. The
# tolerance is for round-off, which can change the number of iterations of a step
@pytest.mark.parametrize('algorithm', ['NewtonLineSearch', 'BFGS', 'SecantNewton'])
def test_number_of_iterations(algorithm):
   history, iterations = dynamic_analysis('BandGeneral', algorithm)
   sparse_history, sparse_iterations = dynamic_analysis('SparseSYM', algorithm)

   assert sparse_iterations == pytest.approx(iterations, rel=0.02)
   assert sparse_history == pytest.approx(history, rel=0.0, abs=1.0e-8*max(map(abs, history)))


# The frame yields and the algorithm Linear does not iterate, so the right-hand side
# is not zero after the step
def test_print_b():
   def right_hand_side(solver):
      frame()
      ops.timeSeries('Linear', 1)
      ops.pattern('Plain', 1, 1)
      ops.load(10*STORIES, 1000.0, 20.0, 3.0)
      define_analysis(solver, 'Linear', integrator=('LoadControl', 1.0))
      assert ops.analyze(1) == 0
      return ops.printB('-ret')

   b = right_hand_side('BandGeneral')
   assert max(map(abs, b)) > 100.0
   assert right_hand_side('SparseSYM') == pytest.approx(b, rel=0.0, abs=1.0e-6)
