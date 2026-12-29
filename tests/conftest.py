import hypothesis

hypothesis.settings.register_profile("ci", deadline=None)

# Use the same profile locally as in CI: the first example of a test is often
# slow (e.g. SymPy warm-up), which made tests fail on Hypothesis' 200ms deadline.
hypothesis.settings.load_profile("ci")
