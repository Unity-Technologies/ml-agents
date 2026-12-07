using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.MLAgents.Actuators;

namespace Unity.MLAgents.Tests.Actuators
{
    [TestFixture]
    public class ActionSegmentTests
    {
        [Test]
        public void TestConstruction()
        {
            var floatArray = new[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f };
            Assert.Throws<ArgumentOutOfRangeException>(
                () => new ActionSegment<float>(floatArray, 100, 1));

            var segment = new ActionSegment<float>(Array.Empty<float>(), 0, 0);
            Assert.AreEqual(segment, ActionSegment<float>.Empty);
        }

        [Test]
        public void TestIndexing()
        {
            var floatArray = new[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f };
            for (var i = 0; i < floatArray.Length; i++)
            {
                var start = 0 + i;
                var length = floatArray.Length - i;
                var actionSegment = new ActionSegment<float>(floatArray, start, length);
                for (var j = 0; j < actionSegment.Length; j++)
                {
                    Assert.AreEqual(actionSegment[j], floatArray[start + j]);
                }
            }
        }

        [Test]
        public void TestIndexingOutOfBounds()
        {
            var floatArray = new[] { 0f, 1f, 2f, 3f };
            var actionSegment = new ActionSegment<float>(floatArray, 1, 2);
            Assert.Throws<IndexOutOfRangeException>(() => { var _ = actionSegment[-1]; });
            Assert.Throws<IndexOutOfRangeException>(() => { var _ = actionSegment[2]; });
            Assert.Throws<IndexOutOfRangeException>(() => actionSegment[2] = 5f);
            Assert.Throws<IndexOutOfRangeException>(() => { var _ = actionSegment[3]; });
            CollectionAssert.AreEqual(new[] { 0f, 1f, 2f, 3f }, floatArray);
        }

        [Test]
        public void TestEnumerator()
        {
            var floatArray = new[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f };
            for (var i = 0; i < floatArray.Length; i++)
            {
                var start = 0 + i;
                var length = floatArray.Length - i;
                var actionSegment = new ActionSegment<float>(floatArray, start, length);
                var j = 0;
                foreach (var item in actionSegment)
                {
                    Assert.AreEqual(item, floatArray[start + j++]);
                }
            }
        }

        [Test]
        public void TestNullConstructor()
        {
            var actionSegment = new ActionSegment<float>(null);
            Assert.IsTrue(actionSegment.Length == 0);
            Assert.IsTrue(actionSegment.Array == Array.Empty<float>());
        }

        [Test]
        public void TestEqualSegmentsHaveEqualHashCodes()
        {
            var a = new ActionSegment<int>(new[] { 1, 2 });
            var b = new ActionSegment<int>(new[] { 1, 2 });
            Assert.IsTrue(a.Equals(b));
            Assert.AreEqual(a.GetHashCode(), b.GetHashCode());
            Assert.IsTrue(new HashSet<ActionSegment<int>> { a }.Contains(b));
        }

        [Test]
        public void TestDefaultSegmentEquals()
        {
            Assert.IsTrue(default(ActionSegment<float>).Equals(default(ActionSegment<float>)));
            Assert.IsTrue(default(ActionSegment<float>).Equals(ActionSegment<float>.Empty));
            Assert.AreEqual(default(ActionSegment<float>).GetHashCode(), ActionSegment<float>.Empty.GetHashCode());
        }

        [Test]
        public void TestEqualActionBuffersHaveEqualHashCodes()
        {
            var a = new ActionBuffers(new[] { 1f, 2f }, new[] { 3 });
            var b = new ActionBuffers(new[] { 1f, 2f }, new[] { 3 });
            Assert.IsTrue(a.Equals(b));
            Assert.AreEqual(a.GetHashCode(), b.GetHashCode());

            var c = new ActionBuffers(new ActionSegment<float>(new[] { 9f, 1f, 2f }, 1, 2), new ActionSegment<int>(new[] { 3 }));
            Assert.IsTrue(a.Equals(c));
            Assert.AreEqual(a.GetHashCode(), c.GetHashCode());
        }
    }
}
