using System.Collections;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.XR.Management;

[DefaultExecutionOrder(50)]
public class PlaceSessionContentAtUser : MonoBehaviour
{
    [Header("References")]
    [SerializeField]
    private Transform sessionContentRoot;

    [Header("Placement relative to the user's starting head pose")]
    [Tooltip("X = right, Y = up, Z = forward in the user's gravity-aligned yaw frame.")]
    [SerializeField]
    private Vector3 userRelativeOffset = new Vector3(0.0f, -0.20f, 0.75f);

    [Header("Tracking Space")]
    [SerializeField]
    private TrackingOriginModeFlags requiredTrackingOriginMode =
        TrackingOriginModeFlags.Unbounded;

    [SerializeField]
    private bool waitForRequiredTrackingOriginMode = true;

    [Header("Options")]
    [SerializeField]
    private bool placeAutomatically = true;

    [SerializeField]
    private bool useHeadYawOnly = true;

    [SerializeField]
    private bool forceUnitScale = true;

    private void Reset()
    {
        sessionContentRoot = transform;
    }

    private void Awake()
    {
        if (sessionContentRoot == null)
        {
            sessionContentRoot = transform;
        }
    }

    private IEnumerator Start()
    {
        if (!placeAutomatically)
        {
            yield break;
        }

        yield return new WaitUntil(() =>
            Camera.main != null &&
            IsHeadPoseTracked() &&
            IsRequiredTrackingOriginActive()
        );

        // Let tracked transforms and any tracking-origin switch propagate once.
        yield return null;

        PlaceContentAtCurrentUserPose();
    }

    public void PlaceContentAtCurrentUserPose()
    {
        if (sessionContentRoot == null || Camera.main == null)
        {
            Debug.LogError(
                "Session content root or Main Camera is missing."
            );
            return;
        }

        Transform head = Camera.main.transform;
        Quaternion placementRotation = useHeadYawOnly
            ? GetGravityAlignedYaw(head)
            : head.rotation;

        Vector3 placementPosition =
            head.position +
            placementRotation * userRelativeOffset;

        sessionContentRoot.SetPositionAndRotation(
            placementPosition,
            placementRotation
        );

        if (forceUnitScale)
        {
            sessionContentRoot.localScale = Vector3.one;
        }

        Debug.Log(
            "Placed session content at " + placementPosition +
            ", rotation " + placementRotation.eulerAngles +
            ", tracking origin " + GetCurrentTrackingOriginMode()
        );
    }

    private static Quaternion GetGravityAlignedYaw(Transform head)
    {
        // Magic Leap/OpenXR world up is gravity aligned. Projecting onto
        // Vector3.up preserves that frame and avoids inheriting head pitch/roll.
        Vector3 horizontalForward =
            Vector3.ProjectOnPlane(head.forward, Vector3.up);

        if (horizontalForward.sqrMagnitude < 1e-6f)
        {
            horizontalForward = Vector3.forward;
        }

        return Quaternion.LookRotation(
            horizontalForward.normalized,
            Vector3.up
        );
    }

    private bool IsRequiredTrackingOriginActive()
    {
        if (!waitForRequiredTrackingOriginMode ||
            requiredTrackingOriginMode == TrackingOriginModeFlags.Unknown)
        {
            return true;
        }

        XRInputSubsystem inputSubsystem = GetInputSubsystem();
        if (inputSubsystem == null)
        {
            return false;
        }

        return inputSubsystem.GetTrackingOriginMode() ==
               requiredTrackingOriginMode;
    }

    private static TrackingOriginModeFlags GetCurrentTrackingOriginMode()
    {
        XRInputSubsystem inputSubsystem = GetInputSubsystem();
        return inputSubsystem != null
            ? inputSubsystem.GetTrackingOriginMode()
            : TrackingOriginModeFlags.Unknown;
    }

    private static XRInputSubsystem GetInputSubsystem()
    {
        if (XRGeneralSettings.Instance == null ||
            XRGeneralSettings.Instance.Manager == null ||
            XRGeneralSettings.Instance.Manager.activeLoader == null)
        {
            return null;
        }

        return XRGeneralSettings.Instance.Manager.activeLoader
            .GetLoadedSubsystem<XRInputSubsystem>();
    }

    private static bool IsHeadPoseTracked()
    {
        InputDevice headDevice =
            InputDevices.GetDeviceAtXRNode(XRNode.Head);

        if (!headDevice.isValid)
        {
            return false;
        }

        if (headDevice.TryGetFeatureValue(
                CommonUsages.isTracked,
                out bool isTracked) &&
            !isTracked)
        {
            return false;
        }

        if (headDevice.TryGetFeatureValue(
                CommonUsages.trackingState,
                out InputTrackingState trackingState))
        {
            InputTrackingState required =
                InputTrackingState.Position |
                InputTrackingState.Rotation;

            return (trackingState & required) == required;
        }

        return true;
    }
}
