import time
from environment import ProductionEnv


class GreedySolver:
    def __init__(self, env: ProductionEnv):
        self.env = env

    def solve(self):
        start_time = time.perf_counter()

        efficiency = []
        for i in range(self.env.n_products):
            total_resource = sum(
                res["usage"][i] / res["limit"]
                for res in self.env.resources.values()
            )
            eff = self.env.profit[i] / total_resource if total_resource > 0 else 0
            efficiency.append((eff, i))

        efficiency.sort(reverse=True)

        quantities = [0] * self.env.n_products
        remaining = {key: res["limit"] for key, res in self.env.resources.items()}
        print_steps = []

        print("\n[solve log] Greedy production start")

        for eff_val, i in efficiency:
            product_name = self.env.products[i]

            max_possible = float("inf")
            for key, res in self.env.resources.items():
                if res["usage"][i] > 0:
                    max_possible = min(max_possible, remaining[key] // res["usage"][i])

            max_possible = int(max_possible)
            quantities[i] = max_possible

            before_remaining = dict(remaining)
            deducted_resources = {}
            for key, res in self.env.resources.items():
                deducted = res["usage"][i] * max_possible
                remaining[key] -= deducted
                deducted_resources[key] = deducted

            print(f"\n[product] {product_name}")
            print(f"  quantity: {max_possible}", end="  ")
            print(f"  efficiency: {eff_val:.2f}")
            print("  resource change:", end="")
            for key, value in remaining.items():
                print(
                    f"    - {key}: {value} = {before_remaining[key]} - {deducted_resources[key]}",
                    end=""
                )
            print()

            print_steps.append(
                {
                    "product": product_name,
                    "efficiency": eff_val,
                    "quantity": max_possible,
                    "before_remaining": before_remaining,
                    "deducted_resources": deducted_resources,
                    "remaining": dict(remaining),
                }
            )

        elapsed = time.perf_counter() - start_time
        result = self.env.evaluate(quantities)

        return {
            "name": "Greedy (log)",
            "quantities": quantities,
            "profit": result["profit"],
            "time": elapsed,
            "feasible": result["feasible"],
            "is_integer": True,
            "resource_usage": result["resource_usage"],
            "details": {
                "steps": print_steps,
                "efficiency_order": [
                    (self.env.products[i], f"{e:.2f}") for e, i in efficiency
                ],
            },
        }


if __name__ == "__main__":
    env = ProductionEnv()
    env.print_problem()

    print("\nGreedy Solver start\n")
    solver = GreedySolver(env)
    result = solver.solve()

    print("\n[Greedy order]")
    print("  efficiency rank: ", end="")
    for name, eff in result["details"]["efficiency_order"]:
        print(f"{name}({eff}) > ", end="")
    print("selected")

    for i, step in enumerate(result["details"]["steps"], 1):
        print(
            f"  {i}. {step['product']} {step['quantity']} units "
            f"(efficiency: {step['efficiency']:.2f})"
        )

    print(f"\ntotal profit: {result['profit']}")
    for i, name in enumerate(env.products):
        print(f"  {name}: {result['quantities'][i]} units")
    print(f"elapsed time: {result['time']:.6f} sec")
