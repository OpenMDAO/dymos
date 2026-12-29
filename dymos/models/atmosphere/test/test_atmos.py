import unittest
import numpy as np

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal, assert_check_partials

from dymos.models.atmosphere.atmos_1976 import USatm1976Comp, USatm1976Data, _build_akima_coefs
from scipy.interpolate import Akima1DInterpolator


class TestAtmosphere(unittest.TestCase):

    def test_atmos_comp_geopotential(self):
        n = USatm1976Data.alt.size

        p = om.Problem(model=om.Group())

        ivc = p.model.add_subsystem('ivc', subsys=om.IndepVarComp(), promotes_outputs=['*'])
        ivc.add_output(name='alt', val=USatm1976Data.alt, units='ft')

        p.model.add_subsystem('atmos', subsys=USatm1976Comp(num_nodes=n, output_dsos_dh=True))
        p.model.connect('alt', 'atmos.h')

        p.setup(force_alloc_complex=True)
        p.run_model()

        T = p.get_val('atmos.temp', units='degR')
        P = p.get_val('atmos.pres', units='psi')
        rho = p.get_val('atmos.rho', units='slug/ft**3')
        sos = p.get_val('atmos.sos', units='ft/s')

        drho_dh = p.get_val('atmos.drhos_dh', units='slug/ft**4')
        dsos_dh = p.get_val('atmos.dsos_dh', units='1/s')

        rho_interp = Akima1DInterpolator(USatm1976Data.alt, rho)
        drho_interp = rho_interp.derivative()(USatm1976Data.alt)
        sos_interp = Akima1DInterpolator(USatm1976Data.alt, sos)
        dsos_interp = sos_interp.derivative()(USatm1976Data.alt)

        assert_near_equal(T, USatm1976Data.T, tolerance=1.0E-4)
        assert_near_equal(P, USatm1976Data.P, tolerance=1.0E-4)
        assert_near_equal(rho, USatm1976Data.rho, tolerance=1.0E-4)
        assert_near_equal(sos, USatm1976Data.a, tolerance=1.0E-4)

        assert_near_equal(drho_interp, drho_dh, tolerance=1.0E-4)
        assert_near_equal(dsos_interp, dsos_dh, tolerance=1.0E-2)

        cpd = p.check_partials(method='cs', out_stream=None)
        assert_check_partials(cpd)

    def test_atmos_comp_geodetic(self):
        n = USatm1976Data.alt.size

        p = om.Problem(model=om.Group())

        ivc = p.model.add_subsystem('ivc', subsys=om.IndepVarComp(), promotes_outputs=['*'])
        ivc.add_output(name='alt', val=USatm1976Data.alt, units='ft')

        p.model.add_subsystem('atmos', subsys=USatm1976Comp(num_nodes=n, h_def='geodetic', output_dsos_dh=True))
        p.model.connect('alt', 'atmos.h')

        p.setup(force_alloc_complex=True)

        h = USatm1976Data.alt * 0.3048  # altitude data in meters
        R0 = 6_356_766  # US 1976 std atm R0 in m
        p.set_val('alt', R0 / (R0 - h) * h, units='m')  # US 1976 std atm geopotential altitude to geodetic (m)

        p.run_model()

        T = p.get_val('atmos.temp', units='degR')
        P = p.get_val('atmos.pres', units='psi')
        rho = p.get_val('atmos.rho', units='slug/ft**3')
        sos = p.get_val('atmos.sos', units='ft/s')

        drho_dh = p.get_val('atmos.drhos_dh', units='slug/ft**4')
        dsos_dh = p.get_val('atmos.dsos_dh', units='1/s')

        # The derivative outputs are with respect to the input altitude, which is geodetic here.
        alt = p.get_val('alt', units='ft')
        rho_interp = Akima1DInterpolator(alt, rho)
        drho_interp = rho_interp.derivative()(alt)
        sos_interp = Akima1DInterpolator(alt, sos)
        dsos_interp = sos_interp.derivative()(alt)

        assert_near_equal(T, USatm1976Data.T, tolerance=1.0E-4)
        assert_near_equal(P, USatm1976Data.P, tolerance=1.0E-4)
        assert_near_equal(rho, USatm1976Data.rho, tolerance=1.0E-4)
        assert_near_equal(sos, USatm1976Data.a, tolerance=1.0E-4)

        assert_near_equal(drho_interp, drho_dh, tolerance=1.0E-4)
        assert_near_equal(dsos_interp, dsos_dh, tolerance=1.0E-2)

        with np.printoptions(linewidth=100000):
            cpd = p.check_partials(method='cs')
        assert_check_partials(cpd)

    def test_derivative_outputs(self):
        """Test drhos_dh and dsos_dh against the derivatives of rho and sos wrt the input altitude."""
        alt = USatm1976Data.alt
        between = np.concatenate([alt[:-1] + frac * np.diff(alt) for frac in (0.1, 0.5, 0.8)])
        outside = np.array([alt[0] - 5000.0, alt[-1] + 10000.0])
        z = np.concatenate([alt, between, outside])

        for h_def in ('geopotential', 'geodetic'):
            with self.subTest(h_def=h_def):
                p = om.Problem()
                p.model.add_subsystem('atmos', promotes=['*'],
                                      subsys=USatm1976Comp(num_nodes=z.size, h_def=h_def, output_dsos_dh=True))
                p.setup(force_alloc_complex=True)

                h = z if h_def == 'geopotential' else z / (1.0 - z * 0.3048 / 6_356_766)
                p.set_val('h', h, units='ft')
                p.run_model()
                drhos_dh = p.get_val('drhos_dh', units='slug/ft**4').copy()
                dsos_dh = p.get_val('dsos_dh', units='1/s').copy()

                p.set_complex_step_mode(True)
                p.set_val('h', h + 1.0E-30j, units='ft')
                p.run_model()
                drho_cs = p.get_val('rho').imag / 1.0E-30
                dsos_cs = p.get_val('sos').imag / 1.0E-30

                np.testing.assert_allclose(drhos_dh, drho_cs, rtol=1.0E-8)

                # dsos_dh uses a separate interpolant of dT/dh, which matches the slope of T only at the table points.
                n = alt.size
                np.testing.assert_allclose(dsos_dh[:n], dsos_cs[:n], rtol=1.0E-8, atol=1.0E-14)

    def test_partials_between_table_points(self):
        """Test the partials with a relative tolerance, since some of them are on the order of 1E-12."""
        # The table points are excluded because the second derivative of an Akima interpolant is not continuous there.
        alt = USatm1976Data.alt
        h = np.concatenate([alt[:-1] + frac * np.diff(alt) for frac in (0.1, 0.5, 0.8)]
                           + [[alt[0] - 5000.0, alt[-1] + 10000.0]])

        for h_def in ('geopotential', 'geodetic'):
            p = om.Problem()
            p.model.add_subsystem('atmos', promotes=['*'],
                                  subsys=USatm1976Comp(num_nodes=h.size, h_def=h_def, output_dsos_dh=True))
            p.setup(force_alloc_complex=True)
            p.set_val('h', h, units='ft')
            p.run_model()

            cpd = p.check_partials(method='cs', out_stream=None)
            for (of, wrt), data in cpd['atmos'].items():
                with self.subTest(h_def=h_def, of=of, wrt=wrt):
                    fwd = np.diag(data['J_fwd'])
                    np.testing.assert_allclose(fwd, np.diag(data['J_fd']), rtol=1.0E-8,
                                               atol=1.0E-10 * np.median(np.abs(fwd)))

    def test_atmos_build_akima_coefs(self):
        coeff_data = _build_akima_coefs(out_stream=None)

        for key, vals in coeff_data.items():
            saved_vals = getattr(USatm1976Data, key.split('.')[-1])
            assert_near_equal(vals, saved_vals, tolerance=1.0E-15)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
