using NUnit.Framework;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

namespace Unity.MLAgents.Tests.Policies
{
    [TestFixture]
    public class BrainParametersTests
    {
        [Test]
        public void TestCloneDefault()
        {
            var original = new BrainParameters();
            var clone = original.Clone();
            Assert.AreEqual(original.VectorObservationSize, clone.VectorObservationSize);
            Assert.AreEqual(original.NumStackedVectorObservations, clone.NumStackedVectorObservations);
            Assert.AreEqual(original.ActionSpec.NumContinuousActions, clone.ActionSpec.NumContinuousActions);
            Assert.AreEqual(original.ActionSpec.BranchSizes, clone.ActionSpec.BranchSizes);
            Assert.IsNull(clone.VectorActionDescriptions);
        }

        [Test]
        public void TestCloneMixedActionSpec()
        {
            var original = new BrainParameters
            {
                VectorActionDescriptions = new[] { "a", "b", "c" },
                ActionSpec = new ActionSpec(2, new[] { 3 }),
            };
            var clone = original.Clone();
            Assert.AreEqual(2, clone.ActionSpec.NumContinuousActions);
            Assert.AreEqual(new[] { 3 }, clone.ActionSpec.BranchSizes);
            Assert.AreEqual(original.VectorActionDescriptions, clone.VectorActionDescriptions);
            Assert.AreNotSame(original.VectorActionDescriptions, clone.VectorActionDescriptions);
        }

        [Test]
        public void TestCloneDoesNotShareBranchSizes()
        {
            var original = new BrainParameters
            {
                VectorActionDescriptions = new[] { "a", "b" },
                ActionSpec = ActionSpec.MakeDiscrete(3, 2),
            };
            var clone = original.Clone();
            Assert.AreNotSame(original.ActionSpec.BranchSizes, clone.ActionSpec.BranchSizes);
            original.ActionSpec.BranchSizes[0] = 5;
            Assert.AreEqual(new[] { 3, 2 }, clone.ActionSpec.BranchSizes);
        }
    }
}
