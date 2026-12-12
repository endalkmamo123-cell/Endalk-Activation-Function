import unittest

import torch
from torch import nn
from torch.autograd import gradcheck

from best_fit_eaf import BestFitEAF


class BestFitEAFTests(unittest.TestCase):
    def test_formula_matches_requested_equation(self) -> None:
        activation = BestFitEAF().double()
        x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.double)
        expected = (
            2.0
            * x
            * torch.sigmoid(activation.beta * x)
            * (1.0 + activation.gamma * torch.tanh(activation.kappa * x))
        )

        torch.testing.assert_close(activation(x), expected)

    def test_controls_obey_constraints_and_are_learnable(self) -> None:
        activation = BestFitEAF()

        self.assertGreater(activation.beta.item(), 0.0)
        self.assertLess(abs(activation.gamma.item()), 1.0)
        self.assertGreater(activation.kappa.item(), 0.0)
        self.assertTrue(all(parameter.requires_grad for parameter in activation.parameters()))

        activation(torch.tensor([-1.0, 0.5, 2.0])).sum().backward()
        for parameter in activation.parameters():
            gradient = parameter.grad
            if gradient is None:
                self.fail("expected gradients for all learnable parameters")
            self.assertTrue(torch.isfinite(gradient).all().item())

    def test_origin_value_and_slope_match_normalized_formula(self) -> None:
        activation = BestFitEAF().double()
        x = torch.tensor(0.0, dtype=torch.double, requires_grad=True)

        output = activation(x)
        slope = torch.autograd.grad(output, x)[0]

        self.assertAlmostEqual(output.item(), 0.0, places=12)
        self.assertAlmostEqual(slope.item(), 1.0, places=12)

    def test_autograd_matches_eaf_specific_g_plus_x_g_prime_derivative(self) -> None:
        activation = BestFitEAF().double()
        x = torch.linspace(-8.0, 8.0, 101, dtype=torch.double, requires_grad=True)
        beta, gamma, kappa = activation.beta, activation.gamma, activation.kappa
        sigmoid = torch.sigmoid(beta * x)
        modulation = 1.0 + gamma * torch.tanh(kappa * x)
        g = sigmoid * modulation
        g_prime = (
            beta * sigmoid * (1.0 - sigmoid) * modulation
            + sigmoid * gamma * kappa * (1.0 - torch.tanh(kappa * x).square())
        )

        actual = torch.autograd.grad(activation(x).sum(), x)[0]
        torch.testing.assert_close(actual, 2.0 * (g + x * g_prime))

    def test_wide_range_outputs_and_derivatives_are_finite(self) -> None:
        activation = BestFitEAF()
        x = torch.linspace(-1000.0, 1000.0, 10001, requires_grad=True)

        output = activation(x)
        derivative = torch.autograd.grad(output.sum(), x)[0]

        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(torch.isfinite(derivative).all().item())

    def test_negative_region_has_nonzero_gradients(self) -> None:
        activation = BestFitEAF()
        x = torch.tensor([-5.0, -2.0, -1.0, -0.5], requires_grad=True)

        derivative = torch.autograd.grad(activation(x).sum(), x)[0]
        self.assertTrue((derivative.abs() > 1e-6).all().item())

    def test_second_derivatives_are_finite(self) -> None:
        activation = BestFitEAF().double()
        x = torch.linspace(-10.0, 10.0, 201, dtype=torch.double, requires_grad=True)

        first_derivative = torch.autograd.grad(
            activation(x).sum(),
            x,
            create_graph=True,
        )[0]
        second_derivative = torch.autograd.grad(first_derivative.sum(), x)[0]

        self.assertTrue(torch.isfinite(second_derivative).all().item())

    def test_deep_network_gradients_are_finite_for_stable_controls(self) -> None:
        torch.manual_seed(0)
        layers = []
        for _ in range(50):
            linear = nn.Linear(16, 16, bias=False)
            with torch.no_grad():
                linear.weight.copy_(torch.eye(16))
            layers.extend((linear, BestFitEAF(initial_gamma=-0.6)))
        model = nn.Sequential(*layers)
        x = torch.full((4, 16), 0.1, requires_grad=True)

        model(x).mean().backward()

        input_gradient = x.grad
        if input_gradient is None:
            self.fail("expected gradients to flow to the network input")
        self.assertTrue(torch.isfinite(input_gradient).all().item())
        self.assertGreater(input_gradient.norm().item(), 1e-8)
        self.assertLess(input_gradient.norm().item(), 1e6)

    def test_random_stress_inputs_are_finite(self) -> None:
        activation = BestFitEAF()
        generator = torch.Generator().manual_seed(7)

        for scale in (1.0, 10.0, 100.0, 1000.0):
            x = (scale * torch.randn(10000, generator=generator)).requires_grad_()
            output = activation(x)
            derivative = torch.autograd.grad(output.sum(), x)[0]

            self.assertTrue(torch.isfinite(output).all().item())
            self.assertTrue(torch.isfinite(derivative).all().item())

    def test_gradcheck(self) -> None:
        activation = BestFitEAF().double()
        x = torch.randn(8, dtype=torch.double, requires_grad=True)

        self.assertTrue(gradcheck(activation, (x,), eps=1e-6, atol=1e-4))

    def test_rejects_invalid_initial_parameters(self) -> None:
        for kwargs in (
            {"initial_beta": 0.0},
            {"initial_gamma": 1.0},
            {"initial_gamma": -1.0},
            {"initial_kappa": -0.1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    BestFitEAF(**kwargs)


if __name__ == "__main__":
    unittest.main()

