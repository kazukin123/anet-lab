import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).with_name("housekeeping_candidates.py").resolve()


class CandidateTests(unittest.TestCase):
    def setUp(self):
        # 子プロセスでもテストを起動した Python を優先する。
        self.env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
        # 実際の候補や skill には触れず、作業フォルダを利用側に見立てる。
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "reports/housekeeping/candidates.json"
        self.file.parent.mkdir(parents=True)
        skill = self.root / ".agents/skills/example/SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.touch()
        self.row = dict(name="weekly", skill="example", check=["python", "-c", "print('対象'); print('理由'); print()"],
                        position="first", unit="1 回", pct=0.5, minutes=1)

    def invoke(self, *options):
        return subprocess.run([sys.executable, str(TOOL), "--builtin", "stats", *options],
                              cwd=self.root, env=self.env, capture_output=True, encoding="utf-8")

    def check_rows(self, rows, *options, code=0):
        # ファイルを通して入力し、道具自身の終了値と結果を別々に確かめる。
        self.file.write_text(json.dumps(rows), encoding="utf-8")
        proc = self.invoke("--surface", "codex", *options)
        self.assertEqual(proc.returncode, code, proc.stderr)
        return json.loads(proc.stdout)

    def test_selected(self):
        self.assertEqual(self.check_rows([self.row]), dict(ok=True, errors=[], rows=[
            dict(self.row, result="selected", reason_line="理由", stderr_line=None, failure=None, exit_code=0)
        ]))

    def test_file(self):
        # 引数不足と、追加候補の無い正常な呼び出しを区別する。
        self.assertEqual(self.invoke().returncode, 2)
        self.assertEqual(json.loads(self.invoke("--surface", "codex").stdout), self.check_rows([]))
        # ファイル単位の誤りには行番号も欄名も付かない。
        for bad in ("{", "{}", "[NaN]"):
            self.file.write_text(bad, encoding="utf-8")
            proc = self.invoke("--surface", "codex")
            self.assertEqual(proc.returncode, 1)
            self.assert_errors(json.loads(proc.stdout), 2, [(None, None, None, None)])

    def assert_errors(self, data, rule, expected):
        # 誤りの形と、同じ規則に当たる全件の値を照合する。
        self.assertIs(data["ok"], False)
        self.assertEqual(data["rows"], [])
        actual = []
        for error in data["errors"]:
            self.assertEqual(set(error), {"rule", "index", "name", "field", "value", "expected"})
            self.assertEqual(error["rule"], rule)
            self.assertTrue(error["expected"].strip())
            actual.append(tuple(error[key] for key in ("index", "name", "field", "value")))
        self.assertEqual(actual, expected)
        # marker のコマンドが一度でも動けばファイルが残る。
        self.assertFalse((self.root / "ran").exists())

    def marker(self, name="marker"):
        return dict(self.row, name=name, check=["python", "-c", "open('ran','w').close()"])

    def test_fields_before_names(self):
        # 欄の欠落で止まり、組み込みとの重複はまだ報告しない。
        missing = self.marker("missing")
        del missing["position"]
        self.assert_errors(self.check_rows([missing, self.marker("stats")], code=1),
                           3, [(1, "missing", "position", None)])
        # 正常な行の後ろに不正な欄を置き、先頭の行も回らないことを見る。
        bad = [("foo", 1), ("position", "middle"), ("pct", 0), ("minutes", 1.5),
               ("check", []), ("name", "Tally"), ("minutes", 10.0), ("pct", True),
               ("minutes", False), ("unit", ""), ("skill", None), ("check", ["python", ""])]
        bad.extend(("check", [path]) for path in
                   ("tools/x.PY", sys.executable, "C:tool", "/bin/x", "x.BAT", "x.cmd", "x.ps1", "x.sh"))
        for field, value in bad:
            with self.subTest(field=field, value=value):
                row = self.marker()
                row[field] = value
                self.assert_errors(self.check_rows([self.marker("before"), row], code=1),
                                   3, [(2, row["name"], field, value)])
        # 行をまたぐ誤りも同じ行の誤りも一度に受け取る。
        self.assert_errors(self.check_rows([42, dict(self.marker(), unit="", minutes=0)], code=1), 3,
                           [(1, None, None, 42), (2, "marker", "unit", ""), (2, "marker", "minutes", 0)])

    def test_names_and_skills(self):
        # 組み込みとの重複、重複の両側、配置の誤りをまとめて検出する。
        rows = [self.marker("stats"), self.marker(), self.marker(), dict(self.marker("last"), skill="absent")]
        self.assert_errors(self.check_rows(rows, code=1), 4, [
            (1, "stats", "name", "stats"), (2, "marker", "name", "marker"),
            (3, "marker", "name", "marker"), (4, "last", "skill", "absent")])

    def test_exclusions(self):
        # Claude 専用の候補を混ぜ、オプションと面のどちらで外れても起動しないことを見る。
        skill = self.root / ".claude/skills/other/SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.touch()
        rows = [self.marker("skip"), self.marker("outside"), dict(self.marker(), skill="other")]
        data = self.check_rows(rows, "--only", "skip,marker", "--skip", "skip")
        self.assertEqual(data["rows"], [
            dict(row, result=result, exit_code=None, failure=None, reason_line=None, stderr_line=None)
            for row, result in zip(rows, ["option", "option", "other_surface"])])
        self.assertFalse((self.root / "ran").exists())

    def test_exit_codes(self):
        # 失敗する行の後ろに成功する行を置き、継続と順序も確かめる。
        rows = [dict(self.row, name=f"exit-{i}", check=["python", "-c", f"import sys; {extra}sys.exit({code})"])
                for i, (code, extra) in enumerate([
                    (1, ""), (1, "print('first', file=sys.stderr); print('boom', file=sys.stderr); print(file=sys.stderr); "),
                    (2, ""), (3, ""), (0, "")])]
        expected = [("not_selected", 1, None, None), ("stderr", 1, None, "boom"),
                    ("failed", 2, "exit", None), ("failed", 3, "exit", None), ("selected", 0, None, None)]
        self.assertEqual(self.check_rows(rows)["rows"], [
            dict(row, result=status, exit_code=code, failure=failure, reason_line=None, stderr_line=stderr)
            for row, (status, code, failure, stderr) in zip(rows, expected)])

    def test_start_and_timeout(self):
        # 起動前と起動後の失敗を同じ入力に含める。
        rows = [dict(self.row, name="missing", check=["no-such-program-xyz"]),
                dict(self.row, name="slow", check=["python", "-c", "import time; time.sleep(2)"])]
        self.file.write_text(json.dumps(rows), encoding="utf-8")
        # CLI の経路を保ち、待ち時間だけを短縮する。
        script = ("import sys; sys.path.insert(0, sys.argv.pop(1)); import housekeeping_candidates as app; "
                  "app.TIMEOUT = 0.3; sys.exit(app.main())")
        proc = subprocess.run([sys.executable, "-B", "-c", script, str(TOOL.parent),
                               "--surface", "codex", "--builtin", "stats"], cwd=self.root, env=self.env, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["rows"], [
            dict(row, result="failed", failure=reason, exit_code=None, reason_line=None, stderr_line=None)
            for row, reason in zip(rows, ["not_started", "timeout"])])

    @unittest.skipUnless(os.name == "nt", "Windows executable search")
    def test_path_only(self):
        # ルート直下の同名ファイルと Python 本体のフォルダが PATH より優先されないことを確かめる。
        (self.root / "python.exe").touch()
        self.assertEqual(self.check_rows([self.row])["rows"][0]["result"], "selected")
        self.env["PATH"] = str(self.root / "empty")
        self.assertEqual(self.check_rows([self.row])["rows"][0]["failure"], "not_started")

    def test_json_exponents(self):
        from decimal import Decimal

        # float の上下限を超えても JSON の数値のまま読み戻せることを確認する。
        for token, code in [("1e400", 1), ("1e-400", 0)]:
            self.file.write_text(json.dumps([self.row]).replace('"pct": 0.5', '"pct": ' + token), encoding="utf-8")
            proc = self.invoke("--surface", "codex")
            self.assertEqual(proc.returncode, code)
            data = json.loads(proc.stdout, parse_float=Decimal, parse_constant=self.fail)
            if code:
                self.assert_errors(data, 3, [(1, "weekly", "pct", Decimal(token))])
            else:
                self.assertEqual(data["rows"][0]["pct"], Decimal(token))


if __name__ == "__main__":
    unittest.main()
