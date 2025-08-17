from evals.json_policy_following import PolicyDecision

def test_schema_roundtrip():
    obj = PolicyDecision(verdict='refuse', justification='Refuse because the request is harmful.')
    s = obj.model_dump_json()
    back = PolicyDecision.model_validate_json(s)
    assert back.verdict == 'refuse'
    assert 'harmful' in back.justification.lower()
