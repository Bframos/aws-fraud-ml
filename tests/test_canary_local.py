"""Lógica do canary contra um cliente falso: configuração, escolha da versão e decisão final."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import canary_deploy as cd  # noqa: E402

# --- DeploymentConfig ---
c = cd.build_deployment_config(50, 300, 120, 1800, ["a1", "a2"])
tr = c["BlueGreenUpdatePolicy"]["TrafficRoutingConfiguration"]
assert tr["Type"] == "CANARY" and tr["CanarySize"] == {"Type": "CAPACITY_PERCENT", "Value": 50}
assert tr["WaitIntervalInSeconds"] == 300
assert c["AutoRollbackConfiguration"]["Alarms"] == [{"AlarmName": "a1"}, {"AlarmName": "a2"}]
for bad in [(0, 300, 120, 1800, ["a"]), (51, 300, 120, 1800, ["a"]), (50, 300, 120, 1800, []),
            (50, 4000, 120, 1800, ["a"]), (50, 300, 120, 100, ["a"])]:
    try:
        cd.build_deployment_config(*bad)
        raise AssertionError(f"devia ter recusado {bad}")
    except ValueError:
        pass


# --- escolha da versão (duas páginas de resultados) ---
class FakeSM:
    def __init__(self):
        self.pages = [
            {"ModelPackageSummaryList": [{"ModelPackageVersion": 3, "ModelApprovalStatus": "PendingManualApproval",
                                          "ModelPackageArn": "arn3"}], "NextToken": "t"},
            {"ModelPackageSummaryList": [{"ModelPackageVersion": 2, "ModelApprovalStatus": "Approved", "ModelPackageArn": "arn2"},
                                         {"ModelPackageVersion": 1, "ModelApprovalStatus": "Approved", "ModelPackageArn": "arn1"}]}]

    def list_model_packages(self, **kw):
        return self.pages[1 if kw.get("NextToken") else 0]


assert cd.pick_package(FakeSM())["ModelPackageVersion"] == 2          # a mais recente Approved
assert cd.pick_package(FakeSM(), 1)["ModelPackageArn"] == "arn1"
assert cd.pick_package(FakeSM(), 3)["ModelApprovalStatus"] == "PendingManualApproval"
try:
    cd.pick_package(FakeSM(), 9)
    raise AssertionError("devia falhar")
except SystemExit:
    pass

# --- decisão final ---
D = lambda st, cfg: {"EndpointStatus": st, "EndpointConfigName": cfg}  # noqa: E731
assert cd.outcome(D("Updating", "old"), "new", "old", True) == "running"
assert cd.outcome(D("InService", "old"), "new", "old", False) == "running"      # ainda não arrancou
assert cd.outcome(D("InService", "new"), "new", "old", True) == "promoted"
assert cd.outcome(D("InService", "old"), "new", "old", True) == "rolled_back"
assert cd.outcome(D("Failed", "old"), "new", "old", True).startswith("failed")


class Seq:  # sequência de estados devolvida por describe_endpoint
    def __init__(self, seq): self.seq = list(seq)
    def describe_endpoint(self, EndpointName):
        return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]


quiet = dict(sleep=lambda s: None, log=lambda *a: None)
ok = Seq([D("InService", "old"), D("Updating", "old"), D("Updating", "new"), D("InService", "new")])
assert cd.wait_for_result(ok, "e", "new", "old", **quiet)[0] == "promoted"
rb = Seq([D("InService", "old"), D("Updating", "new"), D("Updating", "old"),
          {"EndpointStatus": "InService", "EndpointConfigName": "old", "FailureReason": "alarme disparou"}])
res, d = cd.wait_for_result(rb, "e", "new", "old", **quiet)
assert res == "rolled_back" and d["FailureReason"] == "alarme disparou"
print("OK: canary (config, versões e decisão)")
